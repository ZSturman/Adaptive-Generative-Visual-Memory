# Checklist: testing the demo on real devices

**Status on 1 January 2027, version 0.3.0.** The full output is in [`device-results.txt`](device-results.txt).

| Device | Kind | Result |
|---|---|---|
| iPhone 16 Pro Max, iOS 27.3.1, Safari | **Physical** | All required steps pass |
| iPad Pro 12.9-inch (5th generation), iPadOS 27.3.1, Safari | **Physical** | All required steps pass |
| Android 16, Chrome 133 | Emulator | All 30 scripted checks pass, including a virtual camera |
| **Any physical Android phone** | | **Not tested.** None was available |

The maintainer decided that the missing Android phone does not hold back the Python package, as long as this page and the release notes say so. If you have one, `python demo/android.py` takes about 10 minutes.

## The short way

Two scripts do the steps with real touches on the published page.

1. **iPhone or iPad:** connect it by USB, unlock it, and run the test in [`iphone/`](README.md#tested-with). It uses made pictures and takes one camera photo by itself.
2. **Android:** connect it by USB, unlock it, allow USB debugging, and run `python demo/android.py`. It asks for a camera photo when it gets there.

## Open the demo on the phone

**A later version, before it is merged.** With phone and computer on the same private Wi-Fi:

```bash
python demo/build.py
python -m http.server 8000 -d demo/dist      # everyone on this network can open it, so stop it afterwards
```

On the phone open `http://ADDRESS:8000`. On a Mac, `ipconfig getifaddr en0` prints the address. The phone also needs internet for Pyodide.

**On an iPhone, do steps 8 to 11 on the published version instead.** Over plain `http://` on a local network, the Safari engine ran the Python part about ten times slower in our test on a Mac: more than two minutes per picture. Over `https://` it is normal. Chrome's engine was fine both ways. Merging is not releasing, so these steps can wait until after the merge.

**The published version** is at <https://zsturman.github.io/Adaptive-Generative-Visual-Memory/>. Use it for this checklist. It changes only when a pull request is merged.

## Steps

Marks are for physical devices only.

| # | Do this | Expect | iPhone | iPad | Android |
|---|---|---|---|---|---|
| 1 | Open the page | A picture within 5 seconds. No sideways scrolling | ✓ 2.2 s | ✓ 2.5 s | |
| 2 | Drag the strip slowly, then fast, also from its middle | The picture follows. The page does not scroll along | ✓ 20 of 20 drags from 5 places | ✓ 20 of 20 | |
| 3 | Press **Play**, then drag | It plays, and stops when you drag | ✓ | ✓ | |
| 4 | Choose each of the 7 ways on the right | Each loads. The old picture stays until then | ✓ 1.3 s at most | ✓ 1.3 s | |
| 5 | Choose "Remove shapes" on the left and "Lose focus" on the right. Tick **Compare at equal error** | Two different pictures with almost the same dB value | ✓ 22.4 and 22.4 dB | ✓ same | |
| 6 | Tap a control | The page does not zoom in by itself | ✓ | ✓ | |
| 7 | Tap a shape. Then use **Select an area** and drag | The shapes light up, and their number appears | ✓ | ✓ | |
| 8 | Name them and press **Add label** | A status line, then a new label. First use loads about 10 MB | ✓ 9 s | ✓ 10 s | |
| 9 | **Choose a picture**, take one with the camera (on Android: **Take a photo**) | It appears the way the camera showed it | ✓ 11 s, upright | ✓ 12 s | |
| 10 | Choose a large photo (12 MP or more; on an iPhone also one in the default HEIC format) | It works, upright, and the page does not reload by itself | ✓ see below | ✓ see below | |
| 11 | With your own photo, try three other ways | Each appears in under 30 seconds | ✓ 4 s | ✓ 4 s | |
| 12 | Turn the device sideways and back | Nothing is cut off, and the state is kept | ✓ | ✓ | |
| 13 | Switch to another app for a minute and return | The page still works | ✓ | ✓ | |
| 14 | **Save picture** and **Save memory** | Both files can be found and opened | ✓ also opened with `agvm` on a Mac | ✓ same | |
| 15 | Airplane mode, then choose a way not loaded yet | A message, and the old picture stays. It works again online | not tested | not tested | |
| 16 | Largest text size in the settings, or 200% page zoom | Everything can still be read and pressed | not tested | not tested | |
| 17 | VoiceOver or TalkBack: move through the controls | Every button, menu and the strip has a sensible name | not tested | not tested | |

**Required:** 1, 2, 4, 5, 7, 8, 9, 10 and 14. The rest are improvements.

**Step 10 in detail.** Made pictures, red on top and blue below, stored sideways with a rotation note as phones do:

| Picture | iPhone | iPad |
|---|---|---|
| JPEG, 12 MP, from Files | ✓ 10 s | ✓ 16 s |
| HEIC, 12 MP, from Files | ✓ 11 s | ✓ 14 s |
| HEIC, 48 MP, from Files | ✓ 11 s | ✓ 13 s |
| PNG, 1 MP, from Files | ✓ 11 s | ✓ 12 s |
| HEIC, 12 MP, from the photo library | ✓ 13 s | ✓ 15 s |

**What was tested when.** Everything on the iPhone was repeated on the released page. The iPad ran on commit ab68f5c, the same page with the Python package just before 0.3.0. It was locked when the release was out, so it was not repeated.

**Memory.** After several photos one demo tab had used up to 0.9 GB on the iPhone. With many such tabs left open, iOS closed some in the background. One tab at a time was fine.

**Simulated, for information only.** Besides the emulator, `check.py` passes in five browser setups, and axe finds no accessibility violations.

If something fails, note the step, the device, and what the page said, and take a screenshot without private photos in it.
