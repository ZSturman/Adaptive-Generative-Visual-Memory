# Checklist: testing the demo on real phones

**Status: partly done. 0.3.0 waits for the open boxes below.**

- **iPhone 16 Pro Max:** the scripted steps passed with real touches on 31 December 2026, except that the strip moved only by its handle (step 2, and so step 3). That is fixed, but the fixed page has not been on the phone yet. The camera (9) needs a person, and step 10 a photo known to be 12 MP or more and one in HEIC.
- **Android phone:** none tested. All scripted steps pass on an emulator, which does not count.

## The short way

Two scripts do most steps with real touches on the published page.

1. **iPhone:** connect it by USB, unlock it, and run the test in [`iphone/`](README.md#tested-with). Then do steps 9 and 10 by hand.
2. **Android:** connect it by USB, unlock it, allow USB debugging, and run `python demo/android.py`. It asks for a camera photo when it gets there. Then open the two saved files by hand (14), after saving them again from the page, because the script deletes its own.

## Open the demo on the phone

**A later version, before it is merged.** With phone and computer on the same private Wi-Fi:

```bash
python demo/build.py
python -m http.server 8000 -d demo/dist      # everyone on this network can open it, so stop it afterwards
```

On the phone open `http://ADDRESS:8000`. On a Mac, `ipconfig getifaddr en0` prints the address. The phone also needs internet for Pyodide.

**On an iPhone, do steps 8 to 11 on the published version instead.** Over plain `http://` on a local network, the Safari engine ran the Python part about ten times slower in our test on a Mac: more than two minutes per picture. Over `https://` it is normal. Chrome's engine was fine both ways. Merging is not releasing, so these steps can wait until after the merge.

**The published version** is at <https://zsturman.github.io/Adaptive-Generative-Visual-Memory/>. It has everything planned for 0.3.0, so use it for this checklist. It changes only when a pull request is merged.

## Devices

One of each is enough. An older or cheaper phone tells more than a new one.

| | iPhone, Safari | Android, Chrome |
|---|---|---|
| Model | iPhone 16 Pro Max | |
| System version | iOS 27.3.1 | |
| Browser version | Safari 27.3.1 | |
| Date | 31 December 2026, page of commit d8dc2c7 | |

## Steps

Mark each ✓ or ✗ and note what happened.

| # | Do this | Expect | iPhone | Android |
|---|---|---|---|---|
| 1 | Open the page | A picture within 5 seconds. No sideways scrolling | ✓ 2.6 s | |
| 2 | Drag the strip slowly, then fast | The picture follows. The page does not scroll along | ✗ moved only by its handle. Fixed since, **test again** | |
| 3 | Press **Play**, then drag | It plays, and stops when you drag | ✗ same cause. Fixed since, **test again** | |
| 4 | Choose each of the 7 ways on the right | Each loads. The old picture stays until then | ✓ 1.3 s at most | |
| 5 | Choose "Remove shapes" on the left and "Lose focus" on the right. Tick **Compare at equal error** | Two different pictures with almost the same dB value | ✓ 22.4 and 22.4 dB | |
| 6 | Tap a control | The page does not zoom in by itself | ✓ | |
| 7 | Tap a shape. Then use **Select an area** and drag | The shapes light up, and their number appears | ✓ | |
| 8 | Name them and press **Add label** | A status line, then a new label. First use loads about 10 MB | ✓ 9 s | |
| 9 | **Choose a picture**, take one with the camera, upright (on Android: **Take a photo**) | It appears the right way up. Note the seconds: | **open**, needs a person | |
| 10 | Choose a large photo from the library (12 MP or more; on an iPhone also one in the default HEIC format) | It works, and the page does not reload by itself | **open**: the newest library photo worked in 10 s, but its size and format were not recorded | |
| 11 | With your own photo, try three other ways | Each appears in under 30 seconds | ✓ 4 s at most | |
| 12 | Turn the phone sideways and back | Nothing is cut off, and the state is kept | ✓ | |
| 13 | Switch to another app for a minute and return | The page still works | ✓ | |
| 14 | **Save picture** and **Save memory** | Both files can be found and opened | ✓ opened in Preview and Files | |
| 15 | Airplane mode, then choose a way not loaded yet | A message, and the old picture stays. It works again online | open | |
| 16 | Largest text size in the phone's settings, or 200% page zoom | Everything can still be read and pressed | open | |
| 17 | VoiceOver or TalkBack: move through the controls | Every button, menu and the strip has a sensible name | open | |

**Must pass before 0.3.0:** 1, 2, 4, 5, 7, 8, 9, 10 and 14 on both phones. The rest are improvements.

**Simulated, for information only.** The fixed page passes every scripted step on an Android 16 emulator with Chrome 133, including its virtual camera, and in the iPhone 17 Pro simulator (all but the camera). `check.py` passes in five browser setups, and axe finds no accessibility violations.

If something fails, note the step, the device, and what the page said, and take a screenshot without private photos in it.
