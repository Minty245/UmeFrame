UmeFrame - camera hand tracking for the Valve Steam Frame
=====================================================================

What you need
  - A Steam Frame with SSH enabled, on the same network as this PC.
  - For PC games: SteamVR on this PC, started at least once (Steam Link streams them to the Frame).
  - This PC: Windows 10/11 (64-bit) or 64-bit Linux, with an OpenSSH client
    (Windows: Settings > System > Optional features > OpenSSH Client; it's usually already on).
  - Nothing else: the installer brings its own Python (it's fetched the first time, about 30 MB).

Install
  Windows: double-click install.bat
  Linux:   open a terminal here and run ./install.sh

  It asks its questions first, then does the rest on its own:
    - what to install: everything (the Frame and this PC), only the Frame, or only this PC's SteamVR driver;
    - the Frame's address (e.g. steamos@192.168.1.50; remembered for next time), and whether to set up an SSH key
      so the Frame stops asking for its password (now and for later updates);
    - which hand tracking models to use (below);
    - whether to turn on the camera tap: hand tracking reads the cameras through it (docs/CAMTAP.md);
    - if The Lab is installed here: whether to use its robot hands as the hand model you see on the Frame. They're
      made from your own copy (UnityPy is fetched the first time) and stay on this PC and your Frame.

  The hand tracking models:

  1) UmeTrack - Meta's public hand tracking model (the default, and always installed as the fallback). It's built
     here on your PC from Meta's GitHub release: the installer downloads UmeTrack (~20 MB) and one of their sample
     recordings (~85 MB, used to tune the fast 8-bit models). UmeTrack's license is CC BY-NC 4.0: non-commercial
     use only. It doesn't come with this release; each PC fetches its own copy.
  2) Meta's Quest 3 models - the best tracking, plus microgestures (thumb swipes and taps). They're built here on
     your PC from Quest 3 firmware you provide; nothing of Meta's comes with this release. Give the installer the
     BASE URL of your Quest firmware archive (its main address), NOT a link to one firmware file. It picks the two
     builds it needs by itself and fetches only the parts it needs:
       - build 53145330025800520 (hand pose, detector, microgestures)
       - build 51943020052200520 (the motion model, EMM)
     (OTA zips you already have: --firmware-zip, below. Give both builds, or Meta's models come without the motion
     model.)
     UmeTrack is installed too: if Meta's models don't start on the Frame, the tracker uses UmeTrack instead.
  The first time, the installer also downloads the Python packages that build the models (PyTorch CPU and a few
  others, a few hundred MB). Each build takes a few minutes and every file is checked against the tested build
  (sha256). The models are kept on this PC (Windows: %LOCALAPPDATA%\frame-hand-tracking, Linux:
  ~/.local/share/frame-hand-tracking-installer), so later updates reuse them (--rebuild to build again). Meta's hold
  Meta's weights: keep them to yourself.

  On this PC it installs the SteamVR driver PC games get the hands through (Windows:
  %LOCALAPPDATA%\FrameHandTracking\driver\fht, Linux: ~/.local/share/frame-hand-tracking/driver/fht), registers it
  with SteamVR and creates its settings file. If SteamVR is open here, restart it afterwards. The hands arrive on
  UDP 27870: if Windows asks whether SteamVR may use the network, allow it. On Linux with a firewall, open the port
  (ufw: sudo ufw allow 27870/udp; firewalld: sudo firewall-cmd --permanent --add-port=27870/udp, then
  sudo firewall-cmd --reload); the installer reminds you if it sees ufw or firewalld running.
  On the Frame it installs the tracker (a service that starts with the headset), the camera tap, the Frame's own
  SteamVR driver and hand model, the settings page (a window in the SteamVR dashboard), their settings, and
  restarts SteamVR on the Frame.
  Without an SSH key, the Frame asks for its password a few times.

Without the questions
  install.bat --target steamos@192.168.1.50 --yes                      (UmeTrack, the defaults)
  install.bat --target steamos@192.168.1.50 --models meta --firmware https://<your firmware archive>/   (its base URL)
  install.bat --target steamos@192.168.1.50 --models meta --firmware-zip q3_53145330025800520.zip --firmware-zip q3_51943020052200520.zip
  install.bat --target steamos@192.168.1.50 --lab-hands lite --yes
  install.bat --pc-only                     (just this PC's SteamVR driver)
  install.bat --target steamos@192.168.1.50 --uninstall      (or uninstall.bat; add --purge to delete settings too)
  (Linux: ./install.sh with the same options; --help lists them all.)

On the Frame
  Settings page: open UmeFrame from your apps (or run ~/.local/share/frame-hand-tracking/bin/fht_settings); it opens
  as a window in the SteamVR dashboard and quits with its Close button. Tracking on/off, models, hand model and
  color, gestures. Most changes apply straight away; a models change waits for Apply.
  Settings files: ~/.config/frame-hand-tracking/handtracking.conf (tracking) and driver.txt (SteamVR driver, hand model).
  Your own hand model: a rigged hand as a .glb with Valve's or Ultraleap's bone names, copied to
  ~/.config/frame-hand-tracking/hands/<name>.glb, then picked on the settings page's Hand model tab. Bone names and
  how to adapt other hands: docs/HAND_MODELS.md on https://github.com/Minty245/UmeFrame.
  Log: journalctl --user -u fht-trackerd -f

On this PC
  Settings: %LOCALAPPDATA%\FrameHandTracking\driver.txt (Linux: ~/.config/frame-hand-tracking/driver.txt).
  Log: SteamVR's vrserver.txt (lines starting [fht]; "[fht] listening on UDP" means the driver loaded).

Licenses: UmeFrame is MIT. Included: MediaPipe models (Apache-2.0), ONNX Runtime (MIT), ncnn (BSD-3, in the tracker),
uv (MIT/Apache-2.0), and in the hand model: Ultraleap's GenericHand (Apache-2.0), Valve's glove from the SteamVR Unity Plugin (BSD-3),
stb_image (public domain / MIT); in the settings page: RmlUi (MIT), the Inter and JetBrains Mono fonts (OFL).
Nothing from Meta or from any game is included: UmeTrack (CC BY-NC 4.0) and Meta's
models are built on your PC from copies it downloads or you provide.
Source and documentation: https://github.com/Minty245/UmeFrame
