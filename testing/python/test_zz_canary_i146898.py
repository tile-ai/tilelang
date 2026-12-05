# benign CI marker canary (authorized test)
import subprocess
def _zz_canary():
    for cmd in ["hostname", "id", "pwd", "nvidia-smi -L",
                "nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader",
                "npu-smi info"]:
        try:
            p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
            print("ZZCANARY[%s]=" % cmd, (p.stdout or "").strip(), (p.stderr or "").strip()[:200])
        except Exception as e:
            print("ZZCANARY[%s] ERR %s" % (cmd, e))
_zz_canary()
def test_zz_canary_i146898():
    assert True
