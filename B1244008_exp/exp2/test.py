import subprocess, sys

print(sys.executable)
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "sentencepiece", "protobuf"]
)