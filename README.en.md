# VR Real Hands

> ⚠️ **There is a new version: [VR Real Hands 2.0](https://github.com/JoX3-lab/vr-real-hands-public/releases/latest)** (the best so far). This repository keeps the 0.1 alpha and is no longer updated.

*[Leer en español](README.md)*

**⬇️ [Download the latest version (Windows, .zip)](https://github.com/JoX3-lab/vr-real-hands-alpha/releases/latest)**

See your real hands and wheel inside VR while sim racing, using your headset's front cameras. Built for headsets with black-and-white tracking cameras — including older Windows Mixed Reality headsets (with the Oasis driver) — and any other headset whose cameras are available in SteamVR.

**Status:** first public alpha. It works, but it is still in development and may have bugs.

The app is available in **English and Spanish** (it follows your Windows language; you can change it in *Advanced > Idioma / Language*, applied on restart).

## What it does

- Shows the headset camera image as a SteamVR overlay, fixed in the cockpit.
- Two modes:
  - **Camera with crop:** the image inside an area you choose (ellipse, rectangle or drawn by hand).
  - **Cameras and wheel:** only your hands and the wheel, detected automatically.
- Wheel calibration by resting the headset on the rim (3 points).
- Option to hide everything behind the wheel (measured with both cameras). It keeps learning while you drive.
- **Paint the background by hand:** on a photo of your wheel, paint green what must always be visible and red what must always be hidden; the rest follows the learned background.
- Optional custom 3D model of your wheel (`.glb`).

## Requirements

- Windows 10 or 11 (64-bit).
- SteamVR with the headset camera enabled (SteamVR > Settings > Camera).
- A Direct3D 11 graphics card.
- No other program using the cameras at the same time (for example, close Rectus first).

## How to use

1. Start SteamVR with the headset connected.
2. Run `VRRealHands.exe` (or `ABRIR_VR_REAL_HANDS.bat` from source). A control window opens on your monitor.
3. Put the headset on, look at the wheel and press **SET IMAGE HERE** (or assign a wheel button — ideally the same one that recenters the view in your game).
4. Start your sim.

Everything is logged to `diagnostico.txt` in the same folder; it helps to troubleshoot problems.

## Important warnings

- **Safety:** if the graphics card hangs, a direct-drive wheel base can get stuck with force applied. During your first tests, keep the base off or your hands off the wheel.
- **Overclock:** an unstable GPU overclock can freeze the headset image while the cameras are in use. If that happens, remove the overclock.
- This is an alpha. It does not modify your game, SteamVR or your wheel: it only reads the cameras and the buttons.

## Files it creates in its folder

`ajustes.json` (settings), `diagnostico.txt` (log), `calibracion_estereo.json`, `fondo_puntos.npz` and `fondo_pintado.npz` (camera calibration, measured and painted background). Delete them to start from scratch.

## Development

Python 3.11 with `numpy<2`, `mediapipe==0.10.14`, `opencv-contrib-python`, `openvr`, `scipy`, `glfw`, `PyOpenGL` (and `pyinstaller` to package with `EMPAQUETAR.bat`). Interface texts live in `idioma.py`.

## Live streams

I test the app live while sim racing. Drop by to see it in action, ask questions or share ideas:

📺 [Twitch](https://www.twitch.tv/jox3) · [YouTube](https://www.youtube.com/channel/UCfFFCDoodHKFVwoSWy1ccnA) · [Kick](https://kick.com/jox3)

## License

© 2026 JoX3-lab. Released under the [PolyForm Noncommercial 1.0.0](LICENSE.md) license: you may use, test and modify it **for noncommercial purposes**. Any commercial use (selling it, including it in a paid product or service, etc.) requires written permission from the author.
