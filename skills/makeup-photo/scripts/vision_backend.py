"""Select a local landmark detector once for a photo or a whole series."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys


@contextmanager
def open_detector(directory):
    if sys.platform == 'linux':
        from vision_linux import LinuxVision

        detector = LinuxVision()
        try:
            yield detector
        finally:
            detector.close()
    elif sys.platform == 'darwin':
        executable = directory / 'vision'
        subprocess.run(
            ['swiftc', '-O', str(Path(__file__).with_name('vision.swift')),
             '-o', str(executable)], check=True, capture_output=True,
        )

        def detect(thumb, matte):
            result = subprocess.run([executable, thumb, matte], check=True, capture_output=True)
            return json.loads(result.stdout)

        yield detect
    else:
        raise ValueError('Ретушь поддерживается на macOS и Linux.')
