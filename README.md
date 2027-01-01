# UmeFrame

**Camera hand tracking for the Valve Steam Frame.** UmeFrame uses the Frame's own tracking cameras to follow your
hands, and gives them to SteamVR as real tracked hands: finger tracking in games that support it, pinches as button
presses in everything else, and gestures for the dashboard and passthrough. It works in the Frame's own SteamVR and in
PC games streamed to the Frame with Steam Link.

> Status: early release. It works well day to day for us and our testers, but expect rough edges, and expect a
> Steam or SteamOS update to break something now and then.

## What it does

- **Hands in SteamVR**: two tracked hands with a full finger skeleton, on the Frame and on the PC you stream from.
- **Pinch to click**: point with the laser and pinch to click, in the SteamVR dashboard and in games.
- **Controller and hand switching**: pick up a Frame controller and it takes over that hand; put it down and your
  hand takes over again, one hand at a time.
- **Gestures**: open the dashboard, scroll, recenter and toggle passthrough without a controller.
- **A keyboard and touchpad on your desk** (with Meta's models): rest your hands on the desk and type, swipe words or
  move the pointer. [More below](#desk-keyboard-and-touchpad).
- **A hand you can see**: a hand model drawn over your real hand in the dashboard and SteamVR Home. Use the default
  see-through hand, Valve's glove, The Lab's robot hands (from your own copy), or [your own `.glb`](docs/HAND_MODELS.md).
- **Your real hands** instead of a model: cut out of the tracking cameras' pictures, in black and white.
- **Settings on the Frame**: a page in SteamVR Settings, and the **UmeFrame** app with a picture guide to every gesture.

## Where it works

| Where | What you get |
|---|---|
| PC games streamed to the Frame (Steam Link) | Full hands. Games that read SteamVR's finger tracking (Half-Life: Alyx, The Lab and others) get your fingers; other games get pinches as controller buttons. VRChat reads your fingers directly and does its own pinches and gestures. |
| SteamVR games running on the Frame | The same as on the PC. |
| Standalone OpenXR games on the Frame (including Android ones) | Pinches as Frame controller buttons. Finger tracking only if the game asks SteamVR for hand tracking; most don't yet (VRChat's Frame build doesn't). |
| Quest ports that use Meta's own hand tracking add-ons | No hands: those add-ons aren't available on SteamVR. |

Pinches as buttons, when a game only knows controllers:

| Gesture | Button |
|---|---|
| Index pinch | Trigger |
| Fist | Grip |
| Middle pinch | B (left hand: Y) |
| Ring pinch | A (left hand: X) |
| Pinky pinch | Menu (Frame controller games) |
| Thumb swipes (Meta's models) | Thumbstick |

## How it works

```
 Frame's tracking cameras ──> camera tap ──> tracker (fht-trackerd) ──> SteamVR driver on the Frame
                                              │  finds hands, runs the      │
                                              │  hand model, gestures       └──> over the network ──> SteamVR driver
                                              │                                                       on your PC
                                              └──> hand view (the hand you see) + UmeFrame settings
```

1. **Camera tap**: a small library that copies the Frame's tracking camera images as Valve's own tracking service
   receives them. It only reads, except when you change **Tracking frequency** (below): then it also switches the cameras'
   mode (see [docs/CAMTAP.md](docs/CAMTAP.md)).
2. **Tracker** (`fht-trackerd`, a service on the Frame): finds hands in up to four cameras, runs a hand tracking
   model on them, follows each hand in room space and works out pinches and gestures.
3. **SteamVR driver** (`fht`): the same driver runs in the Frame's SteamVR and in your PC's SteamVR. It turns the hand
   data into SteamVR hands: a skeleton fitted to Valve's hand (so game hand models fit), a laser, button inputs, and
   the switching between hands and controllers.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/TRACKERD.md](docs/TRACKERD.md),
[docs/STEAMVR_DRIVER.md](docs/STEAMVR_DRIVER.md).

### The hand tracking models

UmeFrame doesn't ship any hand tracking model of its own. The installer builds one on your PC:

| Models | What they are | Notes |
|---|---|---|
| **UmeTrack** (default) | Meta's public research model, [facebookresearch/UmeTrack](https://github.com/facebookresearch/UmeTrack) | Downloaded from Meta's GitHub and built on your PC. CC BY-NC 4.0: non-commercial use only. Always installed, as the fallback. |
| **Meta's Quest 3 models** | The models Meta's Quest 3 uses | The best tracking, plus thumb swipes and taps, and the desk keyboard and touchpad. Built on your PC from Quest 3 firmware *you* provide. Nothing of Meta's is in this repo or its downloads. |

## Requirements

- A **Steam Frame** with SSH enabled, on the same network as your PC.
- A **PC** with Windows 10/11 (64-bit) or 64-bit Linux, an OpenSSH client, and SteamVR (run at least once) if you
  want hands in PC games.
- **To use your hands while streaming from a PC, UmeFrame has to be on both the Frame and that PC.** With it only on
  the Frame, just your controllers work while streaming, even in the Frame's own menus. Your hands come back when
  you stop streaming.
- Free space on the PC for the model build: the installer fetches its own Python, PyTorch (CPU) and a few packages the first time.

## Install

1. Download the latest **UmeFrame** release for your PC from the [Releases](https://github.com/Minty245/UmeFrame/releases) page and unpack it.
2. Run the installer: **Windows**: double-click `install.bat`. **Linux**: run `./install.sh` in a terminal.
3. Answer its questions (what to install, the Frame's address, which models, the camera tap). Then it builds the
   models, installs everything on the Frame and on this PC, and restarts SteamVR on the Frame.
4. If SteamVR is open on your PC, restart it. The hands arrive on UDP port 27870, so your firewall has to let them
   in. **Windows**: if it asks whether SteamVR may use the network, allow it. **Linux**: if you use a firewall,
   open the port: `sudo ufw allow 27870/udp`, or with firewalld
   `sudo firewall-cmd --permanent --add-port=27870/udp && sudo firewall-cmd --reload`. The installer reminds you
   if it sees one.

The download's `README.txt` has every option, including installing without questions, PC only or Frame only.
To update, run the newer installer the same way: it reuses the models it built before. To remove it: run
`uninstall.bat` (Linux: `./uninstall.sh`). It asks whether to remove it from the Frame, this PC or both, and whether
to keep your settings files for a later reinstall.

### Installing or updating from the Frame itself (no PC)

In a terminal on the Frame (Desktop Mode's Konsole, or SSH from any computer), this downloads the latest release's
Frame part and installs it:

```bash
cd ~ && curl -fLO https://github.com/Minty245/UmeFrame/releases/latest/download/frame_install.sh && curl -fLO https://github.com/Minty245/UmeFrame/releases/latest/download/fht-frame.tar.gz && bash frame_install.sh install-prebuilt fht-frame.tar.gz; rm -f fht-frame.tar.gz
```

It's one line: copy all of it. Then restart SteamVR on the Frame (or add `--restart-steamvr` right after
`fht-frame.tar.gz`, before the `;`). It keeps your settings and the
models you have, so it's the quick way to **update**. It doesn't touch your PC: if you stream from one, run the
[PC installer](#install) there too, or only your controllers will work while streaming.

**No PC at all?** The models can be built on the Frame itself, in a few minutes: measured on a Frame, downloads
included, UmeTrack's took about 1.5 minutes. It needs about 1 GB of downloads the first
time and ~1.3 GB of space for the build tools. (With a PC, the PC installer does the same and also sets up hands in
PC games.) The installer offers it on a first install, or add an option in the same place:

- `--build-models umetrack`: UmeTrack's models, from Meta's public release.
- `--build-models meta --firmware <your firmware archive's base URL>`: Meta's Quest 3 models from firmware you
  provide (UmeTrack's are built too, as the fallback). `--firmware-zip <zip>` takes a firmware zip you
  already have instead.

Do it while you're not playing. Later updates keep the models, so it's a one-time step.

## Using it

**Gestures**

| Gesture | What it does |
|---|---|
| Point, pinch thumb and index | Click with the laser |
| Pinky pinch | Right click (dashboard) / menu (games) |
| Middle pinch, move up or down | Scroll the dashboard. Let go while moving to flick; any pinch stops it |
| Open palm towards you, pinch and let go | Open or close the SteamVR dashboard |
| Open palm towards you, pinch and keep holding | Recenter (like holding the Steam button: let go once the indicator is ready) |
| Both open palms towards you, pinch both, hold still a moment | Toggle passthrough |
| Thumb swipes (Meta's models) | Scroll |
| Tap your thumb on the side of your index finger (Meta's models) | Click |

The same with pictures, and only what you have turned on: open **UmeFrame** from your apps on the Frame and pick **Guide**.

**Controllers**: just pick one up. That hand switches to the controller as soon as it moves in your hand, and back
to your hand a second or two after you put it down and your hand is in view.

### Desk keyboard and touchpad

New, and still experimental. They need **Meta's models**, a hand model that isn't **Off**, and a desk or table.

Rest both hands flat on the desk for a moment and the keyboard appears under them. What you type goes to the Frame as from
a real keyboard. While your hands are on it they don't point or pinch: lift one about 10 cm (4 in) to get its laser back.

| On the keyboard | What it does |
|---|---|
| Pinch the bar below it and move your hand | Moves the keyboard, and turns it. Lifted off the desk, it takes the angle of your hand too |
| Pat the desk twice with both hands, then leave them there | Brings the keyboard under them |
| Press a word's first letter, slide over the others, lift | Types the word (English). Wrong one? Tap another above the keys, or Backspace |
| Tap Shift twice | Caps Lock on or off (a light on Shift shows it) |
| Keep your finger on Backspace, Enter or an arrow | Repeats it |
| Press the space bar and slide along it | Moves the text cursor |
| Press Backspace and slide left | Highlights words, to erase or type over. Nothing is erased while you slide |

The buttons above the keys:

| Button | What it does |
|---|---|
| **Esc**, scissors, two pages, clipboard with an arrow | Esc, cut, copy and paste, as on a real keyboard |
| Clipboard with a list | Shows what you copied before (Frame desktop only). Choose one, then paste it with the button before this one |
| Smiley | Opens the emoji picker (Frame desktop only). It copies the emoji you choose: paste it the same way |
| Touchpad (with the touchpad on) | Turns the keys into one big touchpad, for either hand. Tap it again for the keys |
| Lock | Keeps the keyboard exactly where it is, height too, until you tap it again |
| X | Puts the keyboard away. Pat the desk twice, or rest both hands on it for 3 seconds, to bring it back |

The touchpad on its own has only cut, copy, paste, the lock and the X.

The **touchpad** is off at first. Turn it on in the **Keyboard** tab, beside the keys, below them, or on
its own if your desk is small. Left-handed? Set **Touchpad hand** to **Left**, and it moves to the left of the keys:

| On the touchpad | What it does |
|---|---|
| Slide one finger | Moves the pointer |
| Tap with one, two or three fingers | Click, right click, middle click |
| Tap, then touch again and slide | Drags |
| Slide two fingers | Scrolls |
| Tap "abc" in its corner | Turns it into a small keyboard with numbers, to swipe words on with one hand. The same corner turns it back |

The **Keyboard** tab is in the **UmeFrame** app (not in SteamVR Settings). It also has themes, colors, key sounds, how
see-through the keys are, and **Autocorrect** (off at first). Autocorrect can't tell when you're typing a password, so leave
it off for those.

**Updating from 1.2.0 or older?** Meta's models have to be built once more to add the keyboard. The installer notices and
offers it: say yes and give it your firmware again. Said no? Run it again any time.

### Settings

On the Frame, open **SteamVR Settings → UmeFrame** in the dashboard.

Navigate between the different sections of the settings page by selecting it from the "Tab" select box at the top of the page.

- **Tracking** - Enable/disable UmeFrame, select a model to use, or tweak tracking parameters.
- **Hand model** - All settings related to how & when your hands are rendered. **Real hands** shows your own hands, with a
  slider for how much around them you see.
- **Gestures** - Behavioral tweaks for hand tracking - customize the dashboard, recenter and passthrough gestures, and more.

Most changes apply immediately. Some will ask for confirmation, allowing you to undo the change.

You may also open the standalone **UmeFrame** app from the system dashboard's "+" menu. It has the same settings, plus the
**Keyboard** and **Guide** tabs.

**Tracking → Tracking frequency** sets how often the cameras capture your hands. Higher frequencies make tracking
smoother, quicker and use more battery. Will ask for confirmation first.

| Tracking frequency | Hands | Controllers |
|---|---|---|
| Default | 30 frames a second | Tracked |
| 60 Hz | 60 frames a second | Tracked |
| 90 Hz | 90 frames a second | **Not tracked** (the cameras stop taking the controllers' frames) |

How it works, so you know what it touches: the Frame's tracking service (Valve's XRService) can switch its cameras
between modes and frame rates while it runs, but only from inside, through its own hidden dashboard. When you change
**Tracking frequency**, the camera tap (which already runs inside XRService) calls those same two functions, and also sets the
camera mode XRService has configured, **in XRService's memory only**, so XRService doesn't switch it straight back.
Nothing in Valve's files changes: when XRService restarts it starts from its own settings, and the camera tap applies
your choice again a few seconds later. It only does this on the exact XRService version it was made for (checked
before every switch); on any other version it does nothing and the switch falls back to editing XRService's settings
file and restarting it (head tracking pauses ~15 s). The camera tap only applies a saved **Tracking frequency** choice.

**[Prediction strength](docs/STEAMVR_DRIVER.md#filtering-prediction-and-upsampling)** scales
predicted hand motion. Frame and PC each default to 50%. At 0%, hands still move at display rate.

**Settings files**, for everything else (each setting is explained in the file):
- On the Frame: `~/.config/frame-hand-tracking/handtracking.conf` (tracking) and `~/.config/frame-hand-tracking/driver.txt` (SteamVR driver, hand model).
- On the PC: `%LOCALAPPDATA%\FrameHandTracking\driver.txt` (Linux: `~/.config/frame-hand-tracking/driver.txt`).

**Your own hand model**: [docs/HAND_MODELS.md](docs/HAND_MODELS.md).

## Troubleshooting

| Problem | Try |
|---|---|
| No hands on the Frame | In **SteamVR Settings → UmeFrame → Tracking**, check **Hand tracking**. Check the tracker's log: `journalctl --user -u fht-trackerd -f` on the Frame. |
| UmeFrame says "Tracker not running" | Restart the headset (a full restart, not sleep). If it says "No hand models installed", run the [on-headset installer](#installing-or-updating-from-the-frame-itself-no-pc) again and press Enter when it offers to build them. |
| No hands while streaming, not even in the Frame's menus | UmeFrame isn't on the PC. Run the [PC installer](#install) there and restart SteamVR on the PC. The **UmeFrame** app on the Frame says so too, about 30 seconds into a stream. |
| No hands in PC games | Look in SteamVR's `vrserver.txt` on the PC for lines starting `[fht]`. `[fht] listening on UDP` means the driver loaded; if hands never arrive, check your firewall allows SteamVR on UDP 27870. |
| The desk keyboard doesn't appear | It needs Meta's models, built with 1.3.0 or newer ([how](#desk-keyboard-and-touchpad)), and a hand model that isn't **Off**. Rest both hands flat and side by side, where the headset sees them. |
| Babble Frame Runtime loses the PC after a few minutes of streaming | Update Babble Frame Runtime and SteamVR: both have fixed it. |
| A controller doesn't reach the PC while streaming | Steam Link only shares controllers that are on when streaming starts: turn them on first. Or set **While streaming from a PC, prioritize** to **Controllers** under **Gestures**: controllers can then join any time, but the Frame's own windows need a controller while streaming. |
| Hands drop out | Light helps: very dark or very bright rooms make tracking harder. Keep your hands in front of you, not low at your sides. |

When reporting a problem, please attach the tracker log (`journalctl --user -u fht-trackerd --since "20 min ago" --no-pager > ~/fht_trackerd.txt`)
and `vrserver.txt` from the Frame and the PC (`C:\Program Files (x86)\Steam\logs\vrserver.txt` on Windows).

## Building from source

The release workflow (`.github/workflows/release.yml`) builds everything: the Frame's programs on an ARM64 Linux
runner, the PC driver for Windows and Linux. To build and install onto a Frame from a checkout instead, see
`installer/install_frame.ps1` and [docs/STEAMVR_DRIVER.md](docs/STEAMVR_DRIVER.md). The C++ code builds with CMake;
`fht_tests` runs the unit tests.

## Credits and licences

UmeFrame is made by **Minty** and **Lumince**, and released under the [MIT licence](LICENSE).

It stands on other people's work:
- **Meta**: [UmeTrack](https://github.com/facebookresearch/UmeTrack) (CC BY-NC 4.0, built on your PC, not shipped), and
  the Quest 3 hand tracking models (built on your PC from your own firmware, not shipped).
- **Google**: [MediaPipe Hands](https://github.com/google-ai-edge/mediapipe) models (Apache-2.0).
- **Destin Moss**: the model and word search for swiped words, from [Swipe Keyboard](https://github.com/itsdestin/swipe-keyboard) (MIT).
- **Wolf Garbe**: [SymSpell](https://github.com/wolfgarbe/SymSpell)'s English word list (MIT), for autocorrect.
- [BetterFrameKeyboard](https://github.com/hardwaresteam/BetterFrameKeyboard) (MIT): the color themes for the desk keyboard.
- **Ultraleap**: the GenericHand model (Apache-2.0).
- **Valve**: the glove model from the SteamVR Unity Plugin (BSD-3-Clause) and the OpenVR SDK headers (BSD-3-Clause).
- [ONNX Runtime](https://github.com/microsoft/onnxruntime) (MIT), [ncnn](https://github.com/Tencent/ncnn) (BSD-3-Clause),
  [RmlUi](https://github.com/mikke89/RmlUi) (MIT),
  [stb](https://github.com/nothings/stb) (MIT / public domain), the Inter and JetBrains Mono fonts (OFL),
  [Lucide](https://lucide.dev) icons (ISC / MIT),
  [uv](https://github.com/astral-sh/uv) (MIT / Apache-2.0).

Each folder in `third_party/` has its source and licence. What may and may not go in this repo: [docs/LEGAL.md](docs/LEGAL.md).
UmeFrame isn't affiliated with or endorsed by Valve or Meta.

## AI disclosure

UmeFrame was built with substantial help from AI. Minty and Lumince led it: they decided what it should do and how it
should feel, did the research, tested it on real headsets with a group of testers, and made the calls. Claude
(Anthropic's AI assistant) wrote much of the code and documentation under their direction, and helped read logs and
track down bugs.

## To do

- [ ] Demo video showing it all off
