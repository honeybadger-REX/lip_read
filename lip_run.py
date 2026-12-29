"""Bounded, optional staged execution for the lip_read pipeline."""
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import json
import os
from pathlib import Path
import shutil
import threading
import time

from lip_audio import prepare_audio, remove_processed_audio
from lip_drive import DriveCsvWriter, is_video_done_in_drive, sync_video_to_drive, update_drive_dataset_csv
from lip_export import export_frames, frame_export_exists, write_dataset_csv
from lip_models import TalkNetWorker, WhisperSession
import lip_preprocess as prep


def in_colab():
    return bool(os.environ.get('COLAB_RELEASE_TAG') or os.environ.get('COLAB_GPU')
                or Path('/content/drive/MyDrive').is_dir())


def in_kaggle():
    return bool(os.environ.get('KAGGLE_KERNEL_RUN_TYPE') or os.environ.get('KAGGLE_URL_BASE')
                or Path('/kaggle/working').is_dir())


def prepare_batch_audio(jobs, output, options):
    for job in jobs:
        try:
            if job['ready']:
                continue
            prep.prepare_video_state(job['video'], job['root'], options['parts'], options['frames'],
                                     options['seconds'], options['overlap'], options['asr_config'],
                                     options['video_frames_once'], options.get('crop_mode', 'mouth'))
            if job['data'].exists() or not prep.alignment_needs_audio(job['root'], job['video']):
                continue
            job['audio'] = prepare_audio(job['video'], output / 'audio', output / 'audio_metadata', job['id'])
        except Exception as exc:
            job['error'] = str(exc)
    return jobs


def align_batch(jobs, api, output, options, session, gpu_lock):
    aligned = []
    todo = [j for j in jobs if not j.get('error') and j.get('audio')]
    if todo:
        from contextlib import nullcontext
        # Keep Whisper on GPU for the entire batch instead of offloading after every video.
        ctx = session.use() if (session is not None and hasattr(session, 'use')) else nullcontext()
        with gpu_lock, ctx:
            for job in todo:
                try:
                    prep.transcribe_video(api, job['video'], job['root'], job['audio'],
                                          options['seconds'], options['overlap'], session)
                    aligned.append(job)
                except Exception as exc:
                    job['error'] = str(exc)
    if not aligned:
        return jobs

    def mfa_group(group):
        folders = [prep.alignment_source(j['root'], j['video']) for j in group]
        api.mfa_step(folders, output / '.work', audio_paths={
            folder: job['audio'] for folder, job in zip(folders, group)})

    succeeded = []
    try:
        mfa_group(aligned)
        succeeded = aligned
    except Exception as exc:
        # Isolate a bad video so the rest of the batch can still finish.
        print('Batch MFA failed; retrying individually:', exc)
        for job in aligned:
            try:
                mfa_group([job])
                succeeded.append(job)
            except Exception as individual:
                job['error'] = str(individual)
    for job in succeeded:
        try:
            prep.atomic_json(job['root'] / 'alignment_complete.json', {'complete': True})
            remove_processed_audio(job['audio'], output / 'audio_metadata', job['id'])
        except Exception as exc:
            job['error'] = str(exc)
    return jobs


def _small_done(output, video_id, fingerprint, allow_any_signature=False):
    path = output / '.completed' / f'{video_id}.json'
    if not path.exists():
        return None
    info = json.loads(path.read_text(encoding='utf-8'))
    if not allow_any_signature and info['fingerprint'] != fingerprint:
        raise ValueError('Input or settings changed. Choose a different output folder.')
    if not frame_export_exists(output, video_id, fingerprint,
                               allow_any_signature=allow_any_signature):
        raise ValueError('Completed frame export is missing. Choose a different output folder.')
    return info


def _clean_work(root, output, keep_work, snapshot):
    if not keep_work and root.exists() and root.resolve().parent == (output / '.work').resolve():
        if (root / 'manifest.json').is_file():
            if prep.work_snapshot(root) == snapshot:
                shutil.rmtree(root)
            else:
                print('Staging changed during export; keeping:', root)


def _expected_frame_shape(crop_mode):
    if crop_mode == 'mouth':
        return (96, 96)
    if crop_mode == 'face':
        return (224, 224)
    if crop_mode == 'full':
        return None
    raise ValueError('Invalid crop mode')


def finish_video(job, api, output, options, gpu_lock, session, talknet):
    video, video_id, root, fingerprint = (job[k] for k in ('video', 'id', 'root', 'fingerprint'))
    crop_mode = options.get('crop_mode', 'mouth')
    skip_completed = options.get('skip_completed', False)
    expected_shape = _expected_frame_shape(crop_mode)
    archive = output / f'{video_id}.zip'
    if options['style'] == 'small':
        done = _small_done(output, video_id, fingerprint, allow_any_signature=skip_completed)
        if done:
            return done['words'], done['parts'], None
        if skip_completed and frame_export_exists(output, video_id, fingerprint, allow_any_signature=True):
            manifest = json.loads((output / 'frames' / video_id / 'manifest.json').read_text(encoding='utf-8'))
            return manifest['rows'], 0, None
    elif not archive.exists() and (output / '.completed' / f'{video_id}.json').exists():
        raise ValueError('This video has small output. Choose a new folder for large output.')
    if archive.exists():
        info = prep.read_archive_summary(archive, fingerprint)
        if not frame_export_exists(output, video_id, fingerprint):
            export_frames(prep.read_archived_table(archive), output, video_id, fingerprint,
                          expected_shape=expected_shape)
        if options['style'] == 'small':
            prep.atomic_json(output / '.completed' / f'{video_id}.json', info)
        return info['words'], info['parts'], archive

    words, parts = prep.preprocess_video(
        api, video, root, job['data'], options['parts'], options['workers'], options['frames'],
        gpu_lock, options['seconds'], options['overlap'], session, talknet, options['asr_config'],
        options['video_frames_once'], crop_mode=crop_mode)
    if options['style'] == 'large':
        info = prep.archive_video(root, job['data'], archive, fingerprint, words, parts,
                                  keep_work=options['keep_work'])
        if not frame_export_exists(output, video_id, fingerprint):
            export_frames(prep.read_archived_table(archive), output, video_id, fingerprint,
                          expected_shape=expected_shape)
        return info['words'], info['parts'], archive

    import pandas as pd
    snapshot = prep.work_snapshot(root)
    export_frames(pd.read_pickle(job['data']), output, video_id, fingerprint,
                  expected_shape=expected_shape)
    prep.atomic_json(output / '.completed' / f'{video_id}.json',
                     dict(fingerprint=fingerprint, words=words, parts=parts))
    _clean_work(root, output, options['keep_work'], snapshot)
    return words, parts, None


def run_pipeline(api, pipeline, parts=4, workers=4, log_every=3, combine=True, keep_work=False,
                 transcribe_chunk_seconds=0, transcribe_overlap=2, reuse_models=False,
                 asr_backend='openai', asr_batch_size=1, mfa_batch_size=4,
                 output_style='large', async_stages=False, queue_depth=2, video_frames_once=False,
                 drive_dir=None, crop_mode='mouth', skip_completed=False):
    if min(parts, workers, log_every, asr_batch_size, mfa_batch_size, queue_depth) < 1:
        raise ValueError('Worker, batch, queue and logging sizes must be positive')
    if asr_backend not in ('openai', 'faster-whisper') or output_style not in ('small', 'large'):
        raise ValueError('Invalid backend or output style')
    if crop_mode not in ('mouth', 'face', 'full'):
        raise ValueError('Invalid crop mode')
    if asr_batch_size > 1 and asr_backend != 'faster-whisper':
        raise ValueError('ASR batching requires --asr-backend faster-whisper')
    if async_stages and (in_colab() or in_kaggle()):
        raise ValueError('--async-stages is for local VS Code runs. Omit it in Colab or Kaggle.')
    options = dict(parts=parts, workers=workers, frames=pipeline.frames, seconds=transcribe_chunk_seconds,
                   overlap=transcribe_overlap, style=output_style, keep_work=keep_work,
                   video_frames_once=video_frames_once, crop_mode=crop_mode, skip_completed=skip_completed,
                   asr_config=(dict(backend=asr_backend, batch_size=asr_batch_size)
                               if asr_backend != 'openai' else None))
    output = pipeline.output / 'preprocessed'
    drive_output = (Path(drive_dir) / 'preprocessed') if drive_dir else None
    mount_paths = [pipeline.input, pipeline.output] + ([drive_dir] if drive_dir else [])
    api.ensure_drive_mounted(*mount_paths)
    output.mkdir(parents=True, exist_ok=True)
    if drive_output is not None:
        drive_output.mkdir(parents=True, exist_ok=True)
    videos = pipeline.find_videos(allow_duplicate_stems=True)
    keys = prep.video_keys(videos, pipeline.input)
    jobs = []
    for video in videos:
        video_id = keys[video]
        if video_id in ('', '.', '..') or '/' in video_id or '\\' in video_id:
            raise ValueError('Invalid video ID')
        root = output / '.work' / video_id
        data = root / f'data_{pipeline.frames}f.pkl'
        legacy = output / video_id / data.name
        if legacy.exists() and (root / 'manifest.json').exists():
            data = legacy
        fingerprint = prep.source_fingerprint(video, parts, pipeline.frames, transcribe_chunk_seconds,
                                              transcribe_overlap, options['asr_config'], video_frames_once,
                                              crop_mode=crop_mode)
        local_ready = ((output / f'{video_id}.zip').exists()
                       or (output / '.completed' / f'{video_id}.json').exists()
                       or (skip_completed and (output / 'frames' / video_id / 'manifest.json').is_file()))
        drive_ready = (drive_output is not None
                       and is_video_done_in_drive(drive_output, video_id, fingerprint, output_style,
                                                  allow_any_signature=skip_completed))
        ready = local_ready or drive_ready
        jobs.append(dict(video=video.resolve(), id=video_id, root=root, data=data,
                         fingerprint=fingerprint, ready=ready, drive_ready=drive_ready))
    if combine and output_style == 'large' and any(j['id'] == f'_combined_dataset_{pipeline.frames}f' for j in jobs):
        raise ValueError('A video ID conflicts with the combined dataset archive')
    tracker = prep.ProgressTracker(output / 'progress.csv', log_every)
    drive_tracker = prep.ProgressTracker(drive_output / 'progress.csv', 1) if drive_output is not None else None
    drive_csv = DriveCsvWriter(drive_output) if drive_output is not None else None
    drive_pool = ThreadPoolExecutor(max_workers=1) if drive_output is not None else None
    pending_drive = []
    gpu_lock = threading.Lock()
    completed, failures, succeeded_count = [], 0, 0
    session = talknet = None

    def drain_drive(wait_all=False):
        nonlocal failures, succeeded_count
        still_running = []
        for item in pending_drive:
            job, words, count, archive, start, fut = item
            if not wait_all and not fut.done():
                still_running.append(item)
                continue
            try:
                fut.result()
                if archive:
                    completed.append(archive)
                succeeded_count += 1
                tracker.record(job['id'], 'complete', words, count, archive or output / 'dataset.csv')
                print(job['video'].name, 'complete & synced:', words, 'words in', round(time.perf_counter()-start, 2), 's')
                if tracker.pending == 0 and (output / 'frames').is_dir():
                    write_dataset_csv(output)
            except Exception as exc:
                failures += 1
                tracker.record(job['id'], 'failed', error=exc)
                print(job['video'].name, 'Drive sync failed:', exc)
        pending_drive[:] = still_running

    def _sync_one(job, words, count, archive):
        completion_meta = (dict(fingerprint=job['fingerprint'], words=words, parts=count)
                           if output_style == 'small' else None)
        sync_video_to_drive(output, drive_output, job['id'],
                            archive_path=archive if output_style == 'large' else None,
                            completion_meta=completion_meta)
        drive_csv.append_video(output, job['id'])
        drive_tracker.record(job['id'], 'complete', words, count,
                             (drive_output / archive.name) if archive else (drive_output / 'dataset.csv'))
    try:
        if any(not j['ready'] for j in jobs):
            import importlib.util
            import sys
            import urllib.request
            if crop_mode == 'mouth' and importlib.util.find_spec('mediapipe') is None:
                api.run(sys.executable, '-m', 'pip', 'install', '-q', 'mediapipe')
            api.setup_talknet()
            if crop_mode == 'mouth' and not api.model_path.exists():
                urllib.request.urlretrieve(api.MODEL_URL, api.model_path)
        if reuse_models or asr_backend != 'openai':
            cache = api.home / 'faster_whisper' if asr_backend == 'faster-whisper' else None
            session = WhisperSession(asr_backend, asr_batch_size, reuse_models, cache)
        if reuse_models or video_frames_once:
            talknet = TalkNetWorker(api.repo, persistent=reuse_models)
        batches = [jobs[i:i + mfa_batch_size] for i in range(0, len(jobs), mfa_batch_size)]

        def finish(batch):
            nonlocal failures, succeeded_count
            for job in batch:
                try:
                    if job.get('error'):
                        raise RuntimeError(job['error'])
                    start = time.perf_counter()
                    if job.get('drive_ready'):
                        info_path = drive_output / '.completed' / f"{job['id']}.json"
                        if info_path.is_file():
                            info = json.loads(info_path.read_text(encoding='utf-8'))
                            words, count = info['words'], info['parts']
                        elif skip_completed and (drive_output / 'frames' / job['id'] / 'manifest.json').is_file():
                            info = json.loads((drive_output / 'frames' / job['id'] / 'manifest.json').read_text(encoding='utf-8'))
                            words, count = info['rows'], 0
                        else:
                            info = prep.read_archive_summary(drive_output / f"{job['id']}.zip", job['fingerprint'])
                            words, count = info['words'], info['parts']
                        archive = (drive_output / f"{job['id']}.zip") if output_style == 'large' else None
                        if archive and archive.is_file():
                            completed.append(archive)
                        succeeded_count += 1
                        print(job['video'].name, 'already complete on Drive; skipping')
                        continue
                    words, count, archive = finish_video(job, api, output, options, gpu_lock, session, talknet)
                    # Add video to Google Drive right after ALL processing for this video finishes
                    # (runs on a single background worker so the GPU moves straight to the next video).
                    if drive_output is not None:
                        drain_drive(wait_all=False)
                        fut = drive_pool.submit(_sync_one, job, words, count, archive)
                        pending_drive.append((job, words, count, archive, start, fut))
                        continue
                    if archive:
                        completed.append(archive)
                    succeeded_count += 1
                    # Record video info only AFTER processing completed.
                    tracker.record(job['id'], 'complete', words, count, archive or output / 'dataset.csv')
                    print(job['video'].name, 'complete:', words, 'words in', round(time.perf_counter()-start, 2), 's')
                    if tracker.pending == 0 and (output / 'frames').is_dir():
                        write_dataset_csv(output)
                except Exception as exc:
                    failures += 1
                    tracker.record(job['id'], 'failed', error=exc)
                    print(job['video'].name, 'failed:', exc)
                finally:
                    with gpu_lock:
                        api.kill()

        if async_stages:
            # Bounded batches keep audio and transcripts from accumulating indefinitely.
            with ThreadPoolExecutor(max_workers=1) as audio_pool, ThreadPoolExecutor(max_workers=1) as align_pool:
                pending = deque()
                def submit(batch):
                    audio_future = audio_pool.submit(prepare_batch_audio, batch, output, options)
                    return align_pool.submit(lambda: align_batch(audio_future.result(), api, output, options,
                                                                 session, gpu_lock))
                cursor = 0
                while cursor < len(batches) or pending:
                    while cursor < len(batches) and len(pending) < queue_depth:
                        pending.append(submit(batches[cursor]))
                        cursor += 1
                    finish(pending.popleft().result())
        else:
            for batch in batches:
                finish(align_batch(prepare_batch_audio(batch, output, options), api, output,
                                   options, session, gpu_lock))
    finally:
        if drive_pool is not None:
            drain_drive(wait_all=True)
            drive_pool.shutdown(wait=True)
        if talknet:
            talknet.close()
        if session:
            session.close()
        if succeeded_count > 0:
            tracker.save()
            if (output / 'frames').is_dir():
                write_dataset_csv(output)
            if drive_output is not None:
                drive_tracker.save()
        elif tracker.pending > 0:
            tracker.save()
    if combine and output_style == 'large' and completed:
        import pandas as pd
        import tempfile
        merged = pd.concat([prep.read_archived_table(p) for p in completed], ignore_index=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f'dataset_{pipeline.frames}f.pkl'
            prep.save_dataframe(path, merged)
            prep.write_zip(output / f'_combined_dataset_{pipeline.frames}f.zip', [(path.name, path)])
    print('Progress log:', output / 'progress.csv')
    if drive_output is not None:
        print('Drive dataset:', drive_output / 'dataset.csv')
    print('Videos failed:', failures)
    return failures
