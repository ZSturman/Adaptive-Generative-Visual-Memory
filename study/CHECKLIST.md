# Checklist: running the study

Work from top to bottom. [README.md](README.md) explains each tool, and [EVALUATION.md](../docs/EVALUATION.md) is the plan. **Status: not started. No person has taken part.**

## Before anyone takes part

- [ ] Read the plan. If you want to change a condition, the main result or the decision rule, change it **now** and commit it. Not after the first participant.
- [ ] If this is work for a university, company or clinic, ask its ethics board first.
- [ ] Find two raters who will not take part. You can be one of them.
- [ ] `pip install -e .`, then `python study/build.py`
- [ ] Copy `study/dist` and `study/key.json` to a safe place. Do not rebuild until the results are in.
- [ ] Write down the build number that the command printed: `____________`
- [ ] Go through the practice pictures on the device you will use, then delete those answers. You have now seen pictures, so do not take part yourself.

## Find 16 people

- [ ] Ask adults (18 or older) with normal or corrected vision. Friends, colleagues and local groups are fine. Payment is not needed.
- [ ] Leave out anyone who has seen the test photos, this repository's results, or another person's session.
- [ ] Ask about 20, since some will not show up.
- [ ] Send the invitation from [README.md](README.md#3-run-it).
- [ ] Keep names and appointments in your own calendar. **Never write down which number belongs to whom.**

## Each session (about 25 minutes)

- [ ] Take the next free number from 1 to 16 and tick it off:

  `1 ☐ 2 ☐ 3 ☐ 4 ☐ 5 ☐ 6 ☐ 7 ☐ 8 ☐ 9 ☐ 10 ☐ 11 ☐ 12 ☐ 13 ☐ 14 ☐ 15 ☐ 16 ☐`
- [ ] Computer or tablet, screen at normal brightness, quiet room, notifications off.
- [ ] Open the page with `?p=NUMBER`.
- [ ] Say this, and no more:

  > "You will see pictures that start very simple and become clearer. As soon as you think you know what one shows, press the button and type it. Guessing is fine, and you can change your mind. This tests the software, not you. You can stop whenever you like, and I will delete your answers if you want."
- [ ] Let them read the consent page and tick the box themselves.
- [ ] Do not help, react to answers, or explain what is being compared until they have finished.
- [ ] They press **Save answers**. Check that `answers-NN.json` exists before you close the page.
- [ ] Move the file to `study/answers/`. Then open the page with the next number and let it delete the old answers.
- [ ] Note anything unusual (interruption, device problem) next to the number, without a name.

**Someone stops early.** Ask whether to delete the answers. Give the number to a new person, and use only a complete file.

**When to stop.** At 16 complete files. Do not look at results earlier, and do not add people because a result is "almost" clear.

## Rate the answers

- [ ] 16 files in `study/answers/`, one per number. Make a backup copy.
- [ ] `cd study && python analyze.py sheet answers/*.json`
- [ ] Give `rate-1.csv` to one rater and `rate-2.csv` to the other, with the table of marks from [README.md](README.md#4-rate-the-answers). They work alone.
- [ ] Do not tell raters which picture had which condition. The files do not say.
- [ ] `python analyze.py agree`. Write down kappa: `______`
- [ ] Kappa below 0.6? The marking rule is unclear. Report the value, make the rule clearer, and have both rate everything again.
- [ ] Raters settle `settle.csv` together.

## Analyze and report

- [ ] `python analyze.py report answers/*.json > report.txt`
- [ ] Apply the [decision rule](../docs/EVALUATION.md#when-would-defocus-become-the-default) exactly as written.
- [ ] Report all three comparisons with their intervals, **also those that show nothing**, plus the number of people who stopped, kappa, and how often the originals were named.
- [ ] Write "we could not detect a difference larger than about N points", never "there is no difference".
- [ ] Do not write that AGVM resembles human memory. The study does not test memory.
- [ ] Publish the report. Publish raw answers only if the consent text said so; at present it does not.
- [ ] Delete answers from the devices used.
