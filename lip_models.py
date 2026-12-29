"""Optional reusable model sessions for the experimental fast pipeline."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys


class WhisperSession:
    def __init__(self, backend='openai', batch_size=1, reuse=False, cache_dir=None):
        self.backend, self.batch_size, self.reuse = backend, batch_size, reuse
        self.cache_dir = cache_dir
        self.model = None
        self._depth = 0

    def _load(self):
        if self.backend == 'openai':
            import whisper
            return whisper.load_model('large-v3', device='cuda')
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError('Install faster-whisper to use the faster-whisper backend.') from exc
        return WhisperModel('large-v3', device='cuda', compute_type='float16',
                            download_root=str(self.cache_dir) if self.cache_dir else None)

    @contextmanager
    def use(self):
        if self._depth == 0:
            if self.model is None:
                self.model = self._load()
            elif self.reuse:
                if self.backend == 'openai':
                    self.model.to('cuda')
                else:
                    self.model.model.load_model(keep_cache=True)
        self._depth += 1
        try:
            yield self
        finally:
            self._depth -= 1
            if self._depth == 0:
                if self.reuse:
                    if self.backend == 'openai':
                        self.model.to('cpu')
                    else:
                        self.model.model.unload_model(to_cpu=True)
                else:
                    self.model = None

    def transcribe(self, path):
        if self.backend == 'openai':
            return self.model.transcribe(str(path), language='en', word_timestamps=True,
                                         condition_on_previous_text=False)
        from faster_whisper import BatchedInferencePipeline
        pipeline = BatchedInferencePipeline(model=self.model)
        segments, _ = pipeline.transcribe(str(path), language='en', word_timestamps=True,
                                           batch_size=self.batch_size, condition_on_previous_text=False)
        return {'segments': [{'words': [dict(word=w.word, start=w.start, end=w.end,
                                               probability=w.probability) for w in (s.words or [])]}
                             for s in segments]}

    def close(self):
        self.model = None


class TalkNetWorker:
    """A single reusable TalkNet subprocess. Jobs must be serialized by the caller."""
    def __init__(self, repo, persistent=True):
        self.repo = Path(repo).resolve()
        self.persistent = persistent
        self.process = None

    def run(self, folder):
        if self.process is None:
            script = Path(__file__).with_name('lip_talknet_worker.py').resolve()
            self.process = subprocess.Popen([sys.executable, '-u', str(script), str(self.repo)],
                                            cwd=self.repo, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            text=True, encoding='utf-8')
        proc = self.process
        try:
            proc.stdin.write(json.dumps({'folder': str(Path(folder).resolve())}) + '\n')
            proc.stdin.flush()
            for line in proc.stdout:
                if line.startswith('LIP_WORKER '):
                    reply = json.loads(line[len('LIP_WORKER '):])
                    if not reply['ok']:
                        raise RuntimeError(reply['error'])
                    if not self.persistent:
                        self.close()
                    return
                sys.stderr.write(line)
            raise RuntimeError('TalkNet worker stopped unexpectedly')
        except Exception:
            self.close()
            raise

    def close(self):
        if self.process is not None:
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait()
            self.process.stdout.close()
            self.process = None
