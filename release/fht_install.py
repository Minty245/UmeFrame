#!/usr/bin/env python3
"""UmeFrame installer (release build). Installs everything hand tracking needs:

  On this PC (where the games run): the SteamVR driver, registered with SteamVR, and its settings file (driver.txt).
  On the Steam Frame, over SSH: the tracker (a service that starts with the headset), the camera tap, the Frame's own
  SteamVR driver and hand model, and their settings. UmeTrack's hand tracking models, built here from Meta's public
  UmeTrack release (always, as the default and the fallback); optionally Meta's Quest models, built here from Quest
  firmware you provide; and The Lab's robot hands, made from your own copy of The Lab.

Started by install.bat / install.sh (which run it with the bundled uv), or directly with Python 3.8+:

  install.bat                                     asks everything
  install.sh --target steamos@192.168.1.50 --models meta --firmware https://<your firmware archive>/
  install.sh --target steamos@frame.local --yes   no questions: UmeTrack's models, or keeps Meta's if the Frame has them
  install.sh --pc-only                            just this PC's SteamVR driver
  install.sh --target steamos@frame.local --uninstall
  uninstall.bat / uninstall.sh                    the same as --uninstall (asks where, and whether to keep settings)

Options (anything not given is asked, unless --yes):
  --target USER@HOST     the Frame's SSH address (default: the last one used, else steamos@frame.local)
  --models M             umetrack (default; keep if the Frame already has Meta's), meta (Meta's, built here from
                         firmware; UmeTrack comes too, as the fallback), or keep (leave
                         the Frame's setting as it is).
                         UmeTrack's models are installed whichever you pick.
  --firmware URL         for meta: the BASE URL of your firmware archive (its main address), not a
                         link to one firmware file. It selects the build and fetches only the required parts.
  --firmware-zip Z       for meta, instead of --firmware (advanced): a Quest 3 OTA zip, such as build
                         53145330025800520 (local path or direct URL).
  --rebuild              build the models again even if an earlier build is there
  --camtap / --no-camtap turn the Frame's camera tap on (default) / leave it as it is
  --lab-hands L          The Lab's robot hands as the hand model: lite, full, or no (default: no)
  --pc-only              only this PC's SteamVR driver
  --frame-only           only the Frame
  --no-ssh-key           don't offer to set up an SSH key
  --no-restart           don't restart SteamVR on the Frame afterwards
  --uninstall            remove UmeFrame: the Frame's tracker, camera tap and SteamVR driver, and this PC's
                         SteamVR driver (with --pc-only / --frame-only just one side). Settings files are kept
                         unless --purge
  --purge                with --uninstall: also delete the settings (driver.txt, handtracking.conf, your hand
                         model files), this installer's models, builds and downloads, and its SSH key
  --yes                  don't ask; use the defaults for anything not given

Meta's models hold Meta's weights: they're built and kept on this PC (see DATA below) and copied only to your Frame.
UmeTrack's are CC BY-NC 4.0 (non-commercial use): fetched from Meta's GitHub by this PC, never shipped with this release.
"""
import argparse
import datetime
import json
import os
import re
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

APP = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(APP)
WIN = os.name == 'nt'
BUNDLE = os.path.join(APP, 'frame', 'fht-frame.tar.gz')
FRAME_SCRIPT = os.path.join(APP, 'frame', 'frame_install.sh')
TOOLS = os.path.join(APP, 'model_tools')
UME_TOOLS = os.path.join(APP, 'umetrack_tools')
REQS = os.path.join(APP, 'requirements.txt')
UV = os.environ.get('FHT_UV') or os.path.join(ROOT, 'bin', 'uv.exe' if WIN else 'uv')
if WIN:
    DATA = os.path.join((os.environ.get('LOCALAPPDATA') or os.path.expanduser('~')), 'frame-hand-tracking')
else:
    DATA = os.path.join((os.environ.get('XDG_DATA_HOME') or os.path.expanduser('~/.local/share')), 'frame-hand-tracking-installer')
META_STAGE = os.path.join(DATA, 'meta-models')
META_WORK = os.path.join(DATA, 'meta-build')
VENV = os.path.join(DATA, 'python')
UME_STAGE = os.path.join(DATA, 'umetrack-models')
UME_WORK = os.path.join(DATA, 'umetrack-build')
REMOTE_DIR = '.cache/fht-install'
PYTHON_VERSION = '3.12'
STATE = os.path.join(DATA, 'installer.json')  # remembered answers (the Frame's address)
LAB_TOOL = os.path.join(APP, 'tools', 'extract_lab_hands.py')
LAB_DIR = os.path.join(DATA, 'hands')          # The Lab's hands, made from the user's own copy: never shared
UNITYPY = 'UnityPy==1.25.4'                    # the version extract_lab_hands.py was tested with

# This PC's SteamVR driver: where the driver reads its settings (drivers/steamvr/driver_fht.cpp) and where it's put.
PC_SRC = os.path.join(APP, 'pc', 'fht')
PC_EXAMPLE = os.path.join(APP, 'pc', 'driver.example.txt')
if WIN:
    _local = (os.environ.get('LOCALAPPDATA') or os.path.expanduser('~'))
    PC_DRIVER = os.path.join(_local, 'FrameHandTracking', 'driver', 'fht')
    PC_CONF = os.path.join(_local, 'FrameHandTracking', 'driver.txt')
    OPENVR_PATHS = os.path.join(_local, 'openvr', 'openvrpaths.vrpath')
else:
    PC_DRIVER = os.path.join((os.environ.get('XDG_DATA_HOME') or os.path.expanduser('~/.local/share')),
                             'frame-hand-tracking', 'driver', 'fht')
    PC_CONF = os.path.join((os.environ.get('XDG_CONFIG_HOME') or os.path.expanduser('~/.config')),
                           'frame-hand-tracking', 'driver.txt')
    OPENVR_PATHS = os.path.join((os.environ.get('XDG_CONFIG_HOME') or os.path.expanduser('~/.config')),
                                'openvr', 'openvrpaths.vrpath')

def say(msg=''):
    print(('[fht] ' + msg) if msg else '', flush=True)


def fail(msg):
    print(f'\n[fht] {msg}', file=sys.stderr, flush=True)
    sys.exit(1)


def version():
    try:
        return open(os.path.join(APP, 'VERSION')).read().strip()
    except OSError:
        return '?'


# ------------------------------------------------------------------ prompts
class Ask:
    def __init__(self, enabled):
        self.enabled = enabled and sys.stdin is not None and sys.stdin.isatty()

    def text(self, question, default=''):
        if not self.enabled: return default
        ans = input(f'[fht] {question}' + (f' [{default}]' if default else '') + ': ').strip().strip('"')
        return ans or default

    def choice(self, question, options, default):
        """options: list of (key, label). Returns a key."""
        if not self.enabled: return default
        say(question)
        for i, (k, label) in enumerate(options, 1):
            print(f'       {i}) {label}' + ('   (default)' if k == default else ''))
        while True:
            ans = input('[fht] Choose a number: ').strip()
            if not ans: return default
            if ans.isdigit() and 1 <= int(ans) <= len(options): return options[int(ans) - 1][0]

    def yes(self, question, default=True):
        if not self.enabled: return default
        ans = input(f'[fht] {question} [{"Y/n" if default else "y/N"}]: ').strip().lower()
        return default if not ans else ans.startswith('y')


# ------------------------------------------------------------------ SSH
def ssh_tools(keygen=False):
    ssh, scp, kg = shutil.which('ssh'), shutil.which('scp'), shutil.which('ssh-keygen')
    if WIN:  # prefer Windows' OpenSSH: other copies on PATH (Git, MSYS2, devkitPro) mishandle C:\ paths
        sysdir = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'OpenSSH')
        for name in ('ssh', 'scp', 'ssh-keygen'):
            p = os.path.join(sysdir, name + '.exe')
            if os.path.isfile(p):
                if name == 'ssh': ssh = p
                elif name == 'scp': scp = p
                else: kg = p
    if keygen: return kg
    if not (ssh and scp):
        if WIN:
            fail('ssh/scp not found. Turn on Windows\' "OpenSSH Client": Settings > System > Optional features > '
                 'Add a feature > OpenSSH Client, then run this again.')
        fail('ssh/scp not found: install your distribution\'s OpenSSH client (e.g. openssh-client), then run this again.')
    return ssh, scp


# This installer's own key for the Frame, without a passphrase: a key of yours with a passphrase (and no ssh-agent
# holding it) would ask for that on every connection, which looks just like the Frame asking for its password.
FRAME_KEY = os.path.join(os.path.expanduser('~'), '.ssh', 'frame_hand_tracking_ed25519')


_config_opts = None


def config_opts():
    """Leaves out ~/.ssh/config when ssh refuses it: Windows' OpenSSH stops with "Bad owner or permissions" if another
    account may change the file, which Git's own ssh doesn't mind (UmeFrame #37). Nothing here needs it. -G only reads
    the config, it doesn't connect."""
    global _config_opts
    if _config_opts is None:
        r = subprocess.run([ssh_tools()[0], '-G', 'frame'], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, text=True, errors='replace')
        bad = [l.strip() for l in (r.stderr or '').splitlines() if 'Bad owner or permissions' in l]
        _config_opts = ['-F', 'none'] if r.returncode != 0 and bad else []
        if _config_opts:
            say(f'ssh won\'t use your SSH config ({bad[0]}), so this installer goes on without it. The file isn\'t changed.')
    return _config_opts


def ssh_opts():
    opts = [*config_opts(), '-o', 'ConnectTimeout=15']
    if os.path.isfile(FRAME_KEY):  # only that key is offered, so other keys (or their passphrases) never come up
        opts += ['-i', FRAME_KEY, '-o', 'IdentitiesOnly=yes']
    if not WIN:  # one password prompt for the copy and the remote run (Windows' OpenSSH has no connection sharing)
        cp = os.path.join(tempfile.gettempdir(), f'fht-ssh-{os.getuid()}-%r@%h:%p')
        opts += ['-o', 'ControlMaster=auto', '-o', f'ControlPath={cp}', '-o', 'ControlPersist=120']
    return opts


def copy_to_frame(target, files):
    ssh, scp = ssh_tools()
    say(f'Copying to {target} (enter the Frame\'s password if asked)')
    r = subprocess.run([ssh, *ssh_opts(), target, f'mkdir -p {REMOTE_DIR}'])
    if r.returncode != 0:
        fail(f'Couldn\'t connect to {target}. Is the Frame on, SSH enabled on it, and the address right?')
    r = subprocess.run([scp, *ssh_opts(), *files, f'{target}:{REMOTE_DIR}/'])
    if r.returncode != 0: fail('Copying to the Frame failed (see above)')


def run_on_frame(target, command):
    ssh, _ = ssh_tools()
    return subprocess.run([ssh, *ssh_opts(), '-t', target, command]).returncode


# ------------------------------------------------------------------ Meta's models
def frame_meta_state(target):
    """Meta's models on the Frame, and whether the desk keyboard's (new in 1.3.0) are with them: 'ncnn' (split for
    ncnn), 'onnx' (installed before ncnn: the slower way), 'none' or 'unknown'; True / False."""
    ssh, _ = ssh_tools()
    d = '~/.local/share/frame-hand-tracking/models/umetrack'
    probe = (f'if ls {d}/fwdpe_*.onnx >/dev/null 2>&1; then '
             f'[ -f {d}/fwdpe_backbone.table ] && echo ncnn || echo onnx; else echo none; fi; '
             f'ls {d}/skb_v*.onnx >/dev/null 2>&1 && echo keyboard || echo no-keyboard')
    r = subprocess.run([ssh, *ssh_opts(), target, probe], stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       errors='replace')
    out = (r.stdout or '').strip().splitlines()
    if r.returncode != 0 or len(out) < 2 or out[-2] not in ('ncnn', 'onnx', 'none'): return 'unknown', False
    return out[-2], out[-1] == 'keyboard'


def have_meta_build():
    return os.path.isfile(os.path.join(META_STAGE, 'fwdpe_1view_int8.onnx'))


def meta_build_has_keyboard():
    return have_meta_build() and any(f.startswith('skb_v') for f in os.listdir(META_STAGE))


def last_archive():
    """The firmware archive Meta's models were built from on this PC the last time, or ''."""
    try:
        with open(os.path.join(META_STAGE, 'BUILT'), encoding='utf-8', errors='replace') as f: last = f.read().split()[-1]
    except (OSError, IndexError):
        return ''
    return last if last.startswith(('http://', 'https://')) and not is_single_file(last) else ''


def python_runs(py, code='pass'):
    try:
        return subprocess.run([py, '-c', code], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL).returncode == 0
    except OSError:  # not there, or a link to a Python that's gone
        return False


def build_python():
    """A private Python with the model-build packages (requirements.txt: torch CPU, onnx, onnxruntime, ...), made by
    uv on first use."""
    if os.environ.get('FHT_BUILD_PYTHON'):  # developers: use this Python as is
        return os.environ['FHT_BUILD_PYTHON']
    py = os.path.join(VENV, 'Scripts', 'python.exe') if WIN else os.path.join(VENV, 'bin', 'python')
    if not os.path.isfile(UV):
        fail(f'uv not found at {UV} (it comes with the release, in bin/)')
    if not python_runs(py):
        # It's a thin layer over a Python elsewhere on this PC, and stops working when that one is removed or updated
        # (UmeFrame #38). --clear: replaces what's there.
        say(f'Setting up Python {PYTHON_VERSION} for building the models ' +
            ('again (the one from last time no longer works)' if os.path.isdir(VENV) else '(first time only)'))
        if subprocess.run([UV, 'venv', '--clear', '--python', PYTHON_VERSION, VENV]).returncode != 0:
            fail('Couldn\'t set up Python (uv venv failed; see above)')
    # Every run: puts the exact tested versions in place (uv does nothing when they already are, in under a second).
    if not python_runs(py, 'import torch'):
        say('Installing the model-build packages: torch (CPU), onnx, onnxruntime and a few more (a few hundred MB, '
            'first time only)')
    r = subprocess.run([UV, 'pip', 'install', '--quiet', '--python', py, '--torch-backend', 'cpu', '-r', REQS])
    if r.returncode != 0: fail('Installing the Python packages failed (see above)')
    return py


def is_single_file(f):
    """A firmware zip (a path, or a URL to one file) rather than an archive's base URL."""
    return not f.startswith(('http://', 'https://')) or f.lower().split('?')[0].endswith('.zip')


def build_meta(firmware, optional=False):
    """Builds Meta's models into META_STAGE. An earlier build there stays until the new one is done; optional: a failure
    is only reported (returns False), as the Frame has working models already."""
    py = build_python()
    args = []
    archive = None
    for f in firmware:
        if f.startswith('zip:'):  # --firmware-zip
            z = f[4:]
            if z.startswith(('http://', 'https://')): args += ['--zip', z]
            else:
                if not os.path.isfile(z): fail(f'Firmware zip not found: {z}')
                args += ['--zip', os.path.abspath(z)]
        else:
            if archive: fail(f'Only one archive URL at a time (got {archive} and {f})')
            archive = f; args += ['--archive', f]
    new = META_STAGE + '-new'
    if os.path.isdir(new): shutil.rmtree(new)
    say('Building Meta\'s models from your firmware (a few minutes)')
    r = subprocess.run([py, os.path.join(TOOLS, 'fetch_and_build.py'), *args, '--out', META_WORK, '--stage', new],
                       env={**os.environ, 'PYTHONWARNINGS': os.environ.get('PYTHONWARNINGS', 'ignore')})  # torch's export notes
    if r.returncode != 0 or not os.path.isfile(os.path.join(new, 'fwdpe_1view_int8.onnx')):
        (say if optional else fail)(f'Building Meta\'s models failed (see above). Downloads are kept in {META_WORK}, so a retry is quicker.')
        return False
    with open(os.path.join(new, 'BUILT'), 'w', encoding='utf-8') as f:
        f.write(datetime.datetime.now().strftime('%Y-%m-%d %H:%M') + ' ' + ' '.join(firmware) + '\n')
    if os.path.isdir(META_STAGE): shutil.rmtree(META_STAGE)
    os.rename(new, META_STAGE)
    return True


def umetrack_recipe():
    """Changes when the build script does, so an update to it rebuilds."""
    import hashlib
    return hashlib.sha256(open(os.path.join(UME_TOOLS, 'build_umetrack.py'), 'rb').read()).hexdigest()[:16]


def have_umetrack_build():
    built = os.path.join(UME_STAGE, 'BUILT')
    return (os.path.isfile(os.path.join(UME_STAGE, 'umetrack_1view_int8.onnx')) and os.path.isfile(built)
            and umetrack_recipe() in open(built).read())


def build_umetrack():
    """UmeTrack's models from Meta's public release (tools/umetrack/build_umetrack.py). True if they're ready."""
    py = build_python()
    say('Building UmeTrack\'s models from Meta\'s public UmeTrack release (downloads ~105 MB the first time; a few '
        'minutes)')
    r = subprocess.run([py, os.path.join(UME_TOOLS, 'build_umetrack.py'), '--work', UME_WORK, '--stage', UME_STAGE])
    if r.returncode != 0 or not os.path.isfile(os.path.join(UME_STAGE, 'umetrack_1view_int8.onnx')):
        return False
    with open(os.path.join(UME_STAGE, 'BUILT'), 'w') as f:
        f.write(datetime.datetime.now().strftime('%Y-%m-%d %H:%M') + ' ' + umetrack_recipe() + '\n')
    return True


def split_backbone(stage):
    """The models' image backbones, split off for ncnn (tools/umetrack/split_backbone.py); the Frame makes their 8-bit
    copies. Without them the tracker runs the whole networks in ONNX Runtime, so a failure only costs speed."""
    r = subprocess.run([build_python(), os.path.join(UME_TOOLS, 'split_backbone.py'), stage])
    if r.returncode != 0:
        say(f'Couldn\'t split off the image backbones of the models in {stage} (see above): the Frame will run them in '
            'ONNX Runtime alone (slower)')


def pack_umetrack():
    split_backbone(UME_STAGE)
    tmp = os.path.join(tempfile.gettempdir(), 'fht-umetrack-models.tar.gz')
    with tarfile.open(tmp, 'w:gz') as t:
        for f in sorted(os.listdir(UME_STAGE)):
            if f != 'BUILT': t.add(os.path.join(UME_STAGE, f), arcname=f)
    return tmp


def ask_firmware(ask, optional=False):
    """optional: Enter with no address to offer backs out (returns [])."""
    say('Meta\'s models are built from Quest 3 firmware you provide (nothing of Meta\'s comes with this release).')
    say("Give the BASE URL of your firmware archive (its main address). The installer selects the build and "
        "fetches only the required parts.")
    for _ in range(3):
        ans = ask.text('Firmware archive base URL' + (' (Enter: the one from last time)' if last_archive() else
                                                      ' (Enter: skip)' if optional else ''), last_archive()).strip().strip('"')
        if not ans and optional: return []
        if not ans: fail('No firmware archive given')
        if not is_single_file(ans): return [ans]
        say("That looks like a single firmware file. Use --firmware-zip for OTA zips, or enter the archive's base URL.")
    if optional: return []
    fail('No firmware archive base URL given')


def pack_meta():
    split_backbone(META_STAGE)
    tmp = os.path.join(tempfile.gettempdir(), 'fht-meta-models.tar.gz')
    with tarfile.open(tmp, 'w:gz') as t:
        for f in sorted(os.listdir(META_STAGE)):
            if f != 'BUILT' and not f.startswith('emm_'):
                t.add(os.path.join(META_STAGE, f), arcname=f)
    return tmp


# ------------------------------------------------------------------ remembered answers
def load_state():
    try:
        with open(STATE, encoding='utf-8') as f: return json.load(f)
    except (OSError, ValueError):
        return {}


def save_state(**kv):
    st = load_state(); st.update(kv)
    try:
        os.makedirs(DATA, exist_ok=True)
        with open(STATE, 'w', encoding='utf-8') as f: json.dump(st, f, indent=2)
    except OSError:
        pass


# ------------------------------------------------------------------ SSH: reaching the Frame, and an SSH key
def check_frame(target):
    """'key' (logs in without a password), 'password' (reachable, asks for one) or exits with why it can't connect."""
    ssh, _ = ssh_tools()
    say(f'Checking {target}')
    r = subprocess.run([ssh, *ssh_opts(), '-o', 'BatchMode=yes', target, 'true'],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                       errors='replace')
    if r.returncode == 0: return 'key'
    err = (r.stderr or '').strip()
    if 'REMOTE HOST IDENTIFICATION HAS CHANGED' in err:
        fail(f'The Frame\'s SSH identity has changed since you last connected (normal after a factory reset). If that\'s '
             f'expected, remove the old entry with: ssh-keygen -R {target.split("@")[-1]}  and run this again.')
    # Asks for a password, or it's the first connection (ssh asks to trust the Frame's identity when it logs in)
    if any(m in err for m in ('Permission denied', 'Too many authentication failures', 'Host key verification failed')):
        return 'password'
    fail(f'Couldn\'t reach {target}: {err.splitlines()[-1] if err else "no answer"}\n'
         f'[fht] Is the Frame on and on the same network, SSH enabled on it, and the address right?')


def setup_ssh_key(target):
    """Puts this installer's SSH key on the Frame (making it first), so later connections and updates need no password."""
    if not os.path.isfile(FRAME_KEY):
        kg = ssh_tools(keygen=True)
        if not kg:
            say('ssh-keygen not found; skipping the SSH key'); return False
        os.makedirs(os.path.dirname(FRAME_KEY), exist_ok=True)
        if subprocess.run([kg, '-q', '-t', 'ed25519', '-N', '', '-C', 'frame-hand-tracking', '-f', FRAME_KEY]).returncode != 0:
            say('Couldn\'t make an SSH key; skipping it'); return False
        say(f'Made an SSH key for the Frame: {FRAME_KEY}')
    with open(FRAME_KEY + '.pub', encoding='utf-8') as f: line = f.read().strip()
    ssh, _ = ssh_tools()
    say('Adding this PC\'s key to the Frame (enter the Frame\'s password; the last time it should ask)')
    # tr -d '\r': Windows writes the line with CRLF. The permissions are sshd's rule: it ignores authorized_keys
    # if ~/.ssh or the home folder can be written by others.
    cmd = ('umask 077; mkdir -p ~/.ssh; k=$(tr -d \'\\r\'); touch ~/.ssh/authorized_keys; chmod go-w ~; '
           'chmod 700 ~/.ssh; chmod 600 ~/.ssh/authorized_keys; '
           'grep -qxF "$k" ~/.ssh/authorized_keys || printf "%s\\n" "$k" >> ~/.ssh/authorized_keys')
    # Without our key in the options (not authorized yet), so the password is asked for, not a passphrase
    opts = [*config_opts(), '-o', 'ConnectTimeout=15', '-o', 'PubkeyAuthentication=no']
    r = subprocess.run([ssh, *opts, target, cmd], input=line + '\n', text=True)
    if r.returncode != 0:
        say('Couldn\'t add the key (see above); carrying on with the password'); return False
    return True


def why_no_key(target):
    """After the key was added and still isn't accepted: ssh's own account of the login, the lines that say why."""
    ssh, _ = ssh_tools()
    r = subprocess.run([ssh, '-v', *ssh_opts(), '-o', 'BatchMode=yes', target, 'true'],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                       errors='replace')
    keep = ('Offering public key', 'Server accepts key', 'Authentications that can continue', 'Permission denied',
            'no such identity', 'UNPROTECTED', 'bad permissions', 'Load key')
    lines = [l.strip() for l in (r.stderr or '').splitlines() if any(k in l for k in keep)]
    say('The Frame didn\'t accept the key. What ssh says:\n      ' + '\n      '.join(lines[-8:] or ['(nothing useful)']))


# ------------------------------------------------------------------ this PC's SteamVR driver
def same_path(a, b):
    return os.path.normcase(os.path.normpath(os.path.abspath(a))) == os.path.normcase(os.path.normpath(os.path.abspath(b)))


def read_vrpaths():
    try:
        with open(OPENVR_PATHS, encoding='utf-8-sig') as f: return json.load(f)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        say(f'Couldn\'t read {OPENVR_PATHS}: {e}'); return None


def vrpathreg_exe(vp):
    for rt in (vp or {}).get('runtime') or []:
        p = os.path.join(rt, 'bin', 'win64', 'vrpathreg.exe') if WIN else os.path.join(rt, 'bin', 'vrpathreg.sh')
        if os.path.isfile(p): return p
    return None


def driver_name(folder):
    try:
        with open(os.path.join(folder, 'driver.vrdrivermanifest'), encoding='utf-8-sig') as f:
            return json.load(f).get('name')
    except (OSError, ValueError):
        return None


def other_fht_drivers(vp):
    """Other folders registered with SteamVR as our driver ("fht"): two copies can't both load, and SteamVR may pick
    the old one. A registered folder that's gone counts if it was called fht."""
    out = []
    for d in (vp or {}).get('external_drivers') or []:
        if same_path(d, PC_DRIVER): continue
        name = driver_name(d)
        if name == 'fht' or (name is None and os.path.basename(os.path.normpath(d)).lower() == 'fht'): out.append(d)
    return out


def steamvr_running():
    try:
        if WIN:
            # Bytes: when it isn't running, a German Windows answers with an umlaut that Python can't read as text here
            r = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq vrserver.exe', '/NH'], capture_output=True)
            return b'vrserver.exe' in r.stdout.lower()
        return subprocess.run(['pgrep', '-x', 'vrserver'], stdout=subprocess.DEVNULL).returncode == 0
    except OSError:
        return False


def copy_over(src, dst):
    """Copies the folder src over dst file by file. Windows won't overwrite a DLL that SteamVR has loaded, but it lets
    it be renamed: so a loaded file is moved aside (name.old<time>) and the new one put in its place. SteamVR keeps
    using the old copy until it restarts; leftovers are deleted on the next run once they're free."""
    for dp, _, files in (os.walk(dst) if os.path.isdir(dst) else ()):
        for f in files:
            if re.search(r'\.old\d+$', f):
                try: os.remove(os.path.join(dp, f))
                except OSError: pass
    for dp, _, files in os.walk(src):
        out = os.path.join(dst, os.path.relpath(dp, src))
        os.makedirs(out, exist_ok=True)
        for f in files:
            d = os.path.join(out, f); tmp = d + '.new'
            shutil.copy2(os.path.join(dp, f), tmp)
            try:
                os.replace(tmp, d)
            except PermissionError:
                os.replace(d, f'{d}.old{int(time.time())}')
                os.replace(tmp, d)


def register_driver(vp, folder, add):
    """vrpathreg adddriver/removedriver, or the same edit to openvrpaths.vrpath when vrpathreg isn't there or fails."""
    reg = vrpathreg_exe(vp)
    act = 'adddriver' if add else 'removedriver'
    if reg:
        cmd = [reg, act, folder] if WIN else ['bash', reg, act, folder]
        r = subprocess.run(cmd, capture_output=True, text=True, errors='replace')
        now = read_vrpaths() or {}
        listed = any(same_path(d, folder) for d in now.get('external_drivers') or [])
        if r.returncode == 0 and listed == add: return True
    vp = read_vrpaths()
    if vp is None: return False
    ext = [d for d in vp.get('external_drivers') or [] if not same_path(d, folder)]
    if add: ext.append(folder)
    vp['external_drivers'] = ext or None
    try:
        with open(OPENVR_PATHS, 'w', encoding='utf-8') as f: json.dump(vp, f, indent='\t')
    except OSError as e:
        say(f'Couldn\'t update {OPENVR_PATHS}: {e}'); return False
    return True


def linux_firewall_hint():
    """Linux: the command that lets the hands in, if ufw or firewalld is running (they block UDP 27870 by default).
    Only suggested: changing the firewall needs sudo and is the user's call."""
    if WIN or not shutil.which('systemctl'):
        return None
    def active(unit):
        return subprocess.run(['systemctl', 'is-active', '--quiet', unit], stderr=subprocess.DEVNULL).returncode == 0
    if active('ufw'):
        return 'sudo ufw allow 27870/udp'
    if active('firewalld'):
        return 'sudo firewall-cmd --permanent --add-port=27870/udp && sudo firewall-cmd --reload'
    return None


# Settings files keep what the example said when they were made; these old defaults are brought up to date when a
# file still has exactly that value (a changed value is the user's choice and is left alone).
OLD_DEFAULTS = [
    # 2026-12-06: with 4000, a controller held still in a game flipped to the hand.
    ('controller_rest_no_hand_ms', '4000', '0'),
]


def update_old_defaults(path):
    try:
        with open(path, encoding='utf-8') as f:
            text = f.read()
    except OSError:
        return
    new = text
    for key, old, value in OLD_DEFAULTS:
        new, n = re.subn(r'(?m)^(\s*' + re.escape(key) + r'\s*=\s*)' + re.escape(old) + r'\s*$', r'\g<1>' + value, new)
        if n:
            say(f'{os.path.basename(path)}: {key} {old} -> {value} (the old default)')
    if new != text:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(new)


def add_new_settings(example, path):
    """Settings added by updates since the file was made: added at their defaults, with their comments (values
    already there are kept). conf_merge.py sits next to this script in a release, in installer/ in the repo."""
    for d in (APP, os.path.join(os.path.dirname(APP), 'installer')):
        if os.path.isfile(os.path.join(d, 'conf_merge.py')) and d not in sys.path:
            sys.path.insert(0, d)
    try:
        import conf_merge
        status = conf_merge.merge_file(example, path)
        if status:
            say(status)
    except Exception as e:  # never fails the install: the file works as it is
        say(f'{os.path.basename(path)}: couldn\'t add new settings ({e}); it works as it is')


def install_pc(ask, report):
    """Copies and registers this PC's driver; True when done."""
    if not os.path.isfile(os.path.join(PC_SRC, 'driver.vrdrivermanifest')):
        report.append('This PC: no driver in this download (built without it); see docs/STEAMVR_DRIVER.md to build one')
        return False
    vp = read_vrpaths()
    if not vp or not vrpathreg_exe(vp):
        say(f'SteamVR doesn\'t look set up on this PC yet ({OPENVR_PATHS} has no SteamVR in it).')
        say('Start SteamVR on this PC once (from Steam), close it, then run this again for the PC part.')
        report.append('This PC: skipped (SteamVR not set up here yet: start it once, then run this again)')
        return False
    say(f'Installing the SteamVR driver on this PC: {PC_DRIVER}')
    try:
        copy_over(PC_SRC, PC_DRIVER)
    except OSError as e:
        say(f'Couldn\'t copy the driver ({e}). Close SteamVR on this PC and run this again.')
        report.append('This PC: driver copy failed (close SteamVR here and run again)')
        return False
    with open(os.path.join(os.path.dirname(PC_DRIVER), 'VERSION'), 'w') as f: f.write(version() + '\n')

    for old in other_fht_drivers(vp):
        if ask.yes(f'Another copy of the driver is registered with SteamVR: {old}\n'
                   f'       Remove that registration so this one is used? (the folder itself isn\'t touched)'):
            register_driver(vp, old, add=False)
            say(f'Unregistered {old}')
        else:
            say('Kept it: SteamVR loads one of the two copies, which may be the old one')
    for rt in vp.get('runtime') or []:
        if os.path.isdir(os.path.join(rt, 'drivers', 'fht')):
            say(f'Note: there\'s also a copy in SteamVR\'s own folder ({os.path.join(rt, "drivers", "fht")}); '
                f'delete it so it doesn\'t clash')

    vp = read_vrpaths()
    if any(same_path(d, PC_DRIVER) for d in vp.get('external_drivers') or []):
        say('Already registered with SteamVR')
    elif register_driver(vp, PC_DRIVER, add=True):
        say('Registered with SteamVR')
    else:
        report.append(f'This PC: copied, but couldn\'t register with SteamVR (vrpathreg adddriver "{PC_DRIVER}")')
        return False

    if os.path.isfile(PC_CONF):
        say(f'Settings: {PC_CONF} (kept)')
        update_old_defaults(PC_CONF)
        add_new_settings(PC_EXAMPLE, PC_CONF)
    elif os.path.isfile(PC_EXAMPLE):
        os.makedirs(os.path.dirname(PC_CONF), exist_ok=True)
        shutil.copy(PC_EXAMPLE, PC_CONF)
        say(f'Settings: {PC_CONF} (new, from the example)')

    report.append(f'This PC: SteamVR driver {version()} in {PC_DRIVER}, settings in {PC_CONF}')
    fw = linux_firewall_hint()
    if fw:
        report.append(f'This PC: a firewall is on, which blocks the hands (UDP 27870) unless allowed: {fw}')
    if steamvr_running():
        report.append('This PC: SteamVR is running here: restart it to load the new driver')
    return True


def uninstall_pc(ask, report, purge=False):
    vp = read_vrpaths()
    if vp and any(same_path(d, PC_DRIVER) for d in vp.get('external_drivers') or []):
        register_driver(vp, PC_DRIVER, add=False)
    folder = os.path.dirname(PC_DRIVER)
    try:
        shutil.rmtree(folder)
        report.append('This PC: driver removed from SteamVR' + ('' if purge else f' (settings in {PC_CONF} kept)'))
    except FileNotFoundError:
        report.append('This PC: no driver was installed')
    except OSError:
        report.append(f'This PC: driver unregistered from SteamVR; close SteamVR and delete {folder}')
    if not purge: return
    # Settings (driver.txt), then this installer's own folder (models built here, Python, The Lab's hands, the
    # remembered Frame address) and its SSH key. The folders are only deleted if they hold nothing but ours.
    gone = []
    try:
        os.remove(PC_CONF); gone.append(PC_CONF)
    except FileNotFoundError:
        pass
    except OSError:
        report.append(f'This PC: couldn\'t delete {PC_CONF}')
    for d in (os.path.dirname(folder), os.path.dirname(PC_CONF)):  # FrameHandTracking (Windows); the config folder
        try:
            os.rmdir(d)
        except OSError:
            pass  # missing, or holds something that isn't ours: left alone
    if os.path.isdir(DATA):
        shutil.rmtree(DATA, ignore_errors=True)
        gone.append(DATA) if not os.path.isdir(DATA) else report.append(f'This PC: couldn\'t fully delete {DATA}')
    for k in (FRAME_KEY, FRAME_KEY + '.pub'):
        try:
            os.remove(k); gone.append(k)
        except OSError:
            pass
    report.append('This PC: deleted ' + (', '.join(gone) if gone else 'nothing else (no settings or downloads found)'))


# ------------------------------------------------------------------ The Lab's hands (from the user's own copy)
def steam_libraries():
    roots = []
    if WIN:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam') as k:
                roots.append(winreg.QueryValueEx(k, 'SteamPath')[0])
        except OSError:
            pass
        roots.append(os.path.join(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)'), 'Steam'))
    else:
        roots += [os.path.expanduser('~/.local/share/Steam'), os.path.expanduser('~/.steam/steam'),
                  os.path.expanduser('~/.var/app/com.valvesoftware.Steam/.local/share/Steam')]
    libs = []
    for r in roots:
        libs.append(r)
        try:
            with open(os.path.join(r, 'steamapps', 'libraryfolders.vdf'), encoding='utf-8', errors='replace') as f:
                libs += [p.replace('\\\\', '\\') for p in re.findall(r'"path"\s+"([^"]+)"', f.read())]
        except OSError:
            pass
    seen, out = set(), []
    for l in libs:
        k = os.path.normcase(os.path.normpath(l))
        if k not in seen and os.path.isdir(l): seen.add(k); out.append(l)
    return out


def find_the_lab():
    for lib in steam_libraries():
        lab = os.path.join(lib, 'steamapps', 'common', 'The Lab')
        for sub in ('TheLab/win64/TheLab_Data', 'win64/TheLab_Data', 'TheLab_Data'):  # as extract_lab_hands.py looks
            if os.path.isfile(os.path.join(lab, sub, 'sharedassets0.assets')): return lab
    return None


def lab_hands(kind, lab):
    """Makes The Lab's hands (lite: outer plates only) from the user's copy; kept in LAB_DIR for later runs."""
    name = 'lab_hands_lite' if kind == 'lite' else 'lab_hands'
    out = os.path.join(LAB_DIR, name + '.glb')
    if os.path.isfile(out):
        say(f'The Lab\'s hands: using the ones made earlier ({out})'); return name, out
    if not os.path.isfile(UV): fail(f'uv not found at {UV} (it comes with the release, in bin/)')
    os.makedirs(LAB_DIR, exist_ok=True)
    say(f'Making The Lab\'s hands from your copy ({lab}); the first time this fetches UnityPy (a few MB)')
    cmd = [UV, 'run', '--no-project', '--python', PYTHON_VERSION, '--quiet', '--with', UNITYPY, '--with', 'numpy',
           '--with', 'pillow', LAB_TOOL, lab, '-o', out] + (['--no-interior'] if kind == 'lite' else [])
    if subprocess.run(cmd, env={**os.environ, 'FHT_INSTALLER': '1'}).returncode != 0 or not os.path.isfile(out):
        say('Couldn\'t make The Lab\'s hands (see above); the hand model is left as it is')
        return None, None
    return name, out


# ------------------------------------------------------------------ uninstall
def uninstall(a, ask, report):
    where = 'pc' if a.pc_only else 'frame' if a.frame_only else ask.choice(
        'Remove UmeFrame from where?',
        [('both', 'The Frame and this PC'), ('frame', 'Only the Frame'), ('pc', 'Only this PC\'s SteamVR driver')],
        'both')
    purge = a.purge or ask.yes('Also delete your settings (driver.txt, handtracking.conf, your hand model files) and '
                               'the models, builds and SSH key this installer made? No keeps them for a reinstall',
                               default=False)
    what = {'both': 'the Frame and this PC', 'frame': 'the Frame', 'pc': 'this PC'}[where]
    if not ask.yes(f'Remove UmeFrame from {what}' + (', settings included' if purge else ' (settings are kept)') + '?'):
        say('Nothing removed.'); return
    code = 0
    if where in ('both', 'frame'):
        st = load_state()
        target = a.target or ask.text('Steam Frame address (user@host, or just the IP)', st.get('target', 'steamos@frame.local'))
        if '@' not in target: target = 'steamos@' + target
        check_frame(target)
        copy_to_frame(target, [FRAME_SCRIPT])
        flags = ('' if a.no_restart else ' --restart-steamvr') + (' --purge' if purge else '')
        code = run_on_frame(target, f'bash {REMOTE_DIR}/frame_install.sh uninstall{flags}')
        report.append(('Frame: removed' + (', settings included' if purge else ' (settings kept)')) if code == 0
                      else f'Frame: uninstall failed (exit {code}; see above)')
    if where in ('both', 'pc'):
        uninstall_pc(ask, report, purge and code == 0)  # the SSH key goes only once the Frame's side is done
        if steamvr_running():
            report.append('This PC: SteamVR is running: restart it so it stops looking for the driver')
    finish(report, code)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description='UmeFrame installer', formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split('\n\n', 1)[1])
    ap.add_argument('--target')
    ap.add_argument('--models', choices=['meta', 'umetrack', 'keep'])
    ap.add_argument('--firmware', action='append', default=[])
    ap.add_argument('--firmware-zip', action='append', default=[])
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--camtap', dest='camtap', action='store_true', default=None)
    ap.add_argument('--no-camtap', dest='camtap', action='store_false')
    ap.add_argument('--lab-hands', choices=['lite', 'full', 'no'])
    ap.add_argument('--pc-only', action='store_true')
    ap.add_argument('--frame-only', action='store_true')
    ap.add_argument('--no-ssh-key', action='store_true')
    ap.add_argument('--no-restart', action='store_true')
    ap.add_argument('--uninstall', action='store_true')
    ap.add_argument('--purge', action='store_true')
    ap.add_argument('--yes', action='store_true')
    a = ap.parse_args()
    rebuild_ume = a.rebuild  # (a.rebuild can be turned on below for Meta's models alone)
    ask = Ask(not a.yes)
    report = []

    say(f'UmeFrame {version()} installer ({platform.system()})')
    if not os.path.isfile(BUNDLE) or not os.path.isfile(FRAME_SCRIPT):
        fail(f'This release is incomplete: {BUNDLE} or {FRAME_SCRIPT} is missing')

    if a.uninstall: action = 'uninstall'
    elif a.pc_only: action = 'pc'
    elif a.frame_only: action = 'frame'
    elif a.target or a.models or a.firmware or a.firmware_zip or a.yes: action = 'install'
    else:
        action = ask.choice('What do you want to do?',
                            [('install', 'Install or update everything (the Frame and this PC)'),
                             ('frame', 'Only the Frame (no hands while streaming from this PC, just controllers)'),
                             ('pc', 'Only this PC\'s SteamVR driver (for PC games)'),
                             ('uninstall', 'Uninstall')], 'install')
    do_pc = action in ('install', 'pc', 'uninstall')

    if action == 'pc':
        finish(report, 0 if install_pc(ask, report) else 1); return

    if action == 'uninstall':
        uninstall(a, ask, report); return

    st = load_state()
    target = a.target or ask.text('Steam Frame address (user@host, or just the IP)', st.get('target', 'steamos@frame.local'))
    if '@' not in target: target = 'steamos@' + target
    restart = '' if a.no_restart else '--restart-steamvr'
    login = check_frame(target)
    save_state(target=target)
    if login == 'password' and not a.no_ssh_key and ask.enabled and ask.yes(
            'Set up an SSH key so the Frame stops asking for its password (now and for later updates)?'):
        if setup_ssh_key(target):
            if check_frame(target) == 'key': say('SSH key works: no more passwords')
            else: why_no_key(target)

    # ---- questions first, so the rest can run on its own
    # An update on a Frame that already runs Meta's models keeps them by default (Enter / --yes used to switch it
    # back to UmeTrack on every update, Minty 2026-12-11).
    frame_state, frame_keyboard = 'unknown', False
    if not (a.firmware or a.firmware_zip): frame_state, frame_keyboard = frame_meta_state(target)
    has_meta = frame_state in ('ncnn', 'onnx')
    models = a.models or ask.choice(
        'Which hand tracking models?',
        [('umetrack', 'UmeTrack (Meta\'s public model, built here from their GitHub release; non-commercial license)'),
         ('meta', 'Meta\'s Quest 3 models (built here from Quest firmware you provide; best tracking, microgestures). '
                  'UmeTrack comes too, as the fallback'),
         ('keep', 'Keep what the Frame uses now (UmeTrack\'s models are still installed or updated)')],
        'meta' if a.firmware or a.firmware_zip else 'keep' if has_meta else 'umetrack')
    firmware = [p.strip().strip('"') for f in a.firmware for p in f.split(',') if p.strip()]
    for f in firmware:
        if is_single_file(f):
            fail(f'--firmware takes your firmware archive\'s BASE URL (its main address), not one firmware '
                 f'file ({f}). Use --firmware-zip for an OTA zip.')
    firmware += ['zip:' + p.strip().strip('"') for f in a.firmware_zip for p in f.split(',') if p.strip()]
    # Meta's models from before 1.3.0 have no desk keyboard, and an update keeps or reuses them: offer it once here. The
    # Frame's choice of models stays as it is ('keep'); no, or a failed build, and it keeps the models it has.
    add_keyboard = no_keyboard = False
    keeps_old = models == 'keep' and has_meta and not frame_keyboard
    if keeps_old and meta_build_has_keyboard():
        add_keyboard = True  # built here before, just never copied to this Frame
    elif keeps_old or (models == 'meta' and have_meta_build() and not meta_build_has_keyboard() and not firmware and not a.rebuild):
        no_keyboard = True
        if ask.enabled and ask.yes('New: a keyboard and touchpad on your desk. Your Meta models are from before it came '
                                   'in. Build them again from your firmware to add it? (a few minutes)'):
            firmware = ask_firmware(ask, optional=True)
            add_keyboard = bool(firmware)
    if models == 'meta' and not add_keyboard:
        if not firmware and not a.rebuild and not no_keyboard and have_meta_build() and ask.enabled:
            a.rebuild = not ask.yes('Use Meta\'s models built on an earlier run? (No = build them again from firmware)')
        if (a.rebuild or not have_meta_build()) and not firmware:
            firmware = ask_firmware(ask) if ask.enabled else []
            if not firmware: fail('--models meta needs --firmware <your firmware archive\'s base URL> the first time')

    camtap = a.camtap
    if camtap is None:
        camtap = ask.yes('Hand tracking reads the cameras through a small hook (camtap) in SteamVR\'s camera service on '
                         'the Frame.\n       It only watches the camera frames and changes nothing (docs/CAMTAP.md). '
                         'Turn it on if it isn\'t already?')

    lab_kind = a.lab_hands or 'no'
    lab = find_the_lab() if (a.lab_hands in (None, 'lite', 'full')) else None
    if a.lab_hands in ('lite', 'full') and not lab:
        say('The Lab isn\'t installed on this PC: its hands are skipped'); lab_kind = 'no'
    elif a.lab_hands is None and lab and ask.enabled:
        lab_kind = ask.choice('The Lab is installed here. Use its robot hands as the hand model on the Frame? (made '
                              'from your copy; they stay on this PC and your Frame)',
                              [('no', 'No, keep the hand model as it is'),
                               ('lite', 'The Lab\'s hands, lite (outer plates; lighter on the Frame)'),
                               ('full', 'The Lab\'s hands, full (with the inner mechanics)')], 'no')

    # ---- this PC
    if do_pc: install_pc(ask, report)

    # ---- things made on this PC for the Frame
    files = [FRAME_SCRIPT, BUNDLE]
    meta_tar = ume_tar = None
    if not rebuild_ume and have_umetrack_build():
        say(f'Using UmeTrack\'s models built {open(os.path.join(UME_STAGE, "BUILT")).read().split(" ")[0]} '
            f'({UME_STAGE}; --rebuild to build again)')
        ume_ok = True
    else:
        ume_ok = build_umetrack()
    if ume_ok:
        ume_tar = pack_umetrack(); files.append(ume_tar)
    elif models == 'umetrack':
        fail(f'Building UmeTrack\'s models failed (see above). Downloads are kept in {UME_WORK}, so a retry is quicker.')
    else:
        report.append('UmeTrack: building its models failed (see above), so the Frame has no UmeTrack fallback; run '
                      'this again to retry')
    if models == 'keep':
        # Keeping the models, but Meta's on the Frame may predate ncnn (they then run ~3x slower to find hands, and
        # nothing in this run would fix it): offer the split from the copy built here, without changing the models.
        state = 'none' if add_keyboard else frame_state  # (new ones on their way)
        if state == 'onnx' and have_meta_build():
            if ask.yes('Meta\'s models on the Frame run the slower way (no ncnn copy; installed before it came in). '
                       'Make the faster copy from the models built on this PC? (a few seconds; nothing is rebuilt and '
                       'the Frame keeps the same models)'):
                meta_tar = pack_meta(); files.append(meta_tar)
                report.append('Meta\'s models: ncnn copy added (faster hand finding and tracking)')
            else:
                report.append('Meta\'s models: still the slower way (no ncnn copy); say yes next time, or pick Meta\'s '
                              'models to add it')
        elif state == 'onnx':
            report.append('Meta\'s models on the Frame run the slower way (no ncnn copy) and this PC has no build of '
                          'them: run this again and pick Meta\'s models (with your firmware) to add it')
    if add_keyboard and firmware and not build_meta(firmware, optional=True):
        report.append('Desk keyboard: not added, building Meta\'s models again failed (see above). Everything else works '
                      'as before; run this again to retry')
        no_keyboard = add_keyboard = False
        firmware = []  # Meta's models chosen: the ones built before
    if models == 'meta' or add_keyboard:
        if add_keyboard: pass
        elif firmware or a.rebuild or not have_meta_build():
            build_meta(firmware)
        else:
            built = open(os.path.join(META_STAGE, 'BUILT'), encoding='utf-8', errors='replace').read().split(' ', 2)[:2] if os.path.isfile(
                os.path.join(META_STAGE, 'BUILT')) else ['earlier']
            say(f'Using Meta\'s models built {" ".join(built)} ({META_STAGE}; --rebuild to build again)')
        meta_tar = pack_meta(); files.append(meta_tar)
        if meta_build_has_keyboard():
            no_keyboard = False
            if add_keyboard: report.append('Desk keyboard: added. Rest both hands flat on your desk and it appears under them')
        elif firmware or a.rebuild:
            no_keyboard = False
            report.append('Desk keyboard: not there, the firmware you gave doesn\'t have its models')
    if no_keyboard:
        report.append('Desk keyboard: not there, your Meta models are from before it came in. To add it, run this again '
                      'and say yes to building them again')
    hand_name = hand_glb = None
    if lab_kind in ('lite', 'full'):
        hand_name, hand_glb = lab_hands(lab_kind, lab)
        if hand_glb: files.append(hand_glb)

    # ---- the Frame
    say(f'Installing {version()} on {target}: models = {models}')
    try:
        copy_to_frame(target, files)
    finally:
        if meta_tar and os.path.exists(meta_tar): os.remove(meta_tar)  # Meta's weights: no copy left in TEMP
        if ume_tar and os.path.exists(ume_tar): os.remove(ume_tar)
    cmd = f'bash {REMOTE_DIR}/frame_install.sh install-prebuilt {REMOTE_DIR}/fht-frame.tar.gz {restart}'
    cmd += ' --camtap' if camtap else ' --no-camtap'
    if models != 'keep': cmd += f' --models {models}'
    if meta_tar: cmd += f' --meta-models {REMOTE_DIR}/fht-meta-models.tar.gz'
    if ume_tar: cmd += f' --umetrack-models {REMOTE_DIR}/fht-umetrack-models.tar.gz'
    if hand_glb: cmd += f' --hand-glb {REMOTE_DIR}/{os.path.basename(hand_glb)} --hand-model {hand_name}'
    code = run_on_frame(target, cmd + f'; rc=$?; rm -f {REMOTE_DIR}/fht-frame.tar.gz; exit $rc')
    if code == 0:
        report.insert(0, f'Frame: {version()} installed on {target} (models: {models}' +
                      (f', hand model: {hand_name}' if hand_name else '') + ')')
        if not camtap: report.insert(1, 'Frame: camera tap not turned on by this run (if it was off, hands get no '
                                        'camera frames: run this again and say yes)')
    else:
        report.insert(0, f'Frame: the install failed (exit {code}; see above)')
    finish(report, code)


def finish(report, code):
    if report:
        say(); say('Summary:')
        for line in report: print('       - ' + line, flush=True)
    if code == 0 and any(l.startswith('This PC: SteamVR driver') for l in report):
        say('PC games: start SteamVR on this PC and stream to the Frame with Steam Link. Its log (vrserver.txt) should '
            'show "[fht] listening on UDP".')
    say('Done.' if code == 0 else 'Finished with errors (see above).')
    sys.exit(code)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        fail('Stopped.')
