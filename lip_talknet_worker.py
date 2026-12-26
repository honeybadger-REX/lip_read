"""Run upstream TalkNet demo jobs with cached inference models in a subprocess."""
import contextlib
import glob
import json
from pathlib import Path
import sys
import traceback

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
demo = None
detector = speaker = None
speaker_loaded = False


def run(folder):
    global demo, detector, speaker, speaker_loaded
    if demo is None:
        sys.argv = ['demoTalkNet.py', '--videoName', 'clip', '--videoFolder', str(folder)]
        import demoTalkNet as demo
        detector_type, speaker_type = demo.S3FD, demo.talkNet

        def get_detector(*args, **kwargs):
            global detector
            if detector is None:
                detector = detector_type(*args, **kwargs)
            else:
                detector.net.to('cuda')
                detector.device = 'cuda'
            return detector

        def get_speaker(*args, **kwargs):
            global speaker
            if speaker is None:
                speaker = speaker_type(*args, **kwargs)
                load = speaker.loadParameters
                def load_once(path):
                    global speaker_loaded
                    if not speaker_loaded:
                        load(path)
                        speaker_loaded = True
                speaker.loadParameters = load_once
            else:
                speaker.to('cuda')
            return speaker

        demo.S3FD, demo.talkNet = get_detector, get_speaker
        demo.visualization = lambda *args: None  # The dataset uses tracks and scores.
    demo.args.videoFolder = str(folder)
    demo.args.videoName = 'clip'
    demo.args.videoPath = sorted(glob.glob(str(folder / 'clip.*')))[0]
    demo.args.savePath = str(folder / 'clip')
    try:
        demo.main()
    finally:
        import torch
        if detector is not None:
            detector.net.to('cpu')
            detector.device = 'cpu'
        if speaker is not None:
            speaker.to('cpu')
        torch.cuda.empty_cache()


for line in sys.stdin:
    try:
        request = json.loads(line)
        with contextlib.redirect_stdout(sys.stderr):
            run(Path(request['folder']))
        reply = {'ok': True}
    except Exception:
        reply = {'ok': False, 'error': traceback.format_exc()}
    print('LIP_WORKER ' + json.dumps(reply), flush=True)
