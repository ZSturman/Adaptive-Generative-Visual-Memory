# Study: what do people still recognize?

Everything needed to run the 16-person study in [EVALUATION.md](../docs/EVALUATION.md). **Nobody has taken part yet.** The [checklist](CHECKLIST.md) lists every step. The person running it needs about a day in total: 20 minutes per participant, and an hour or two for each of two raters.

## 1. Build it once

```bash
pip install -e .
python study/build.py
```

This takes a few minutes and writes two things. **Keep both unchanged until the results are in**, because answers only fit the build that made them:

- `study/dist/`: the page, 8 MB. It works offline.
- `study/key.json`: which picture and condition each trial is. Do not show it to participants or raters.

## 2. Try it yourself

```bash
python -m http.server --bind 127.0.0.1 -d study/dist 8000
```

Open `http://localhost:8000/?p=1`, go through the two practice pictures and a few more, then delete the answers. You have now seen some pictures, so do not take part.

## 3. Run it

**One device (simplest).** Start the page as above. Before each person, open `http://localhost:8000/?p=N` with their number.

**Remotely.** Put the contents of `study/dist` on any static host and send each person their own link, ending in `?p=N`. The page sends nothing back, but every web host sees visitors' IP addresses. Say so in the invitation.

- Give out the numbers 1 to 16, each once. The number decides which condition goes with which picture. Someone who stops early can be replaced by another person with the same number; keep only one file per number.
- Use a screen of at least tablet size, and do not help or comment on answers.
- At the end the person presses **Save answers** and gives you `answers-NN.json`. Collect the files in `study/answers/`, which git ignores.
- Closing the page loses nothing: the same link continues where it stopped.
- If someone wants to stop, open the page with the next number. It offers to save or delete what is there.

An invitation you can use:

> I am testing software that simplifies pictures, and I want to know when people can still tell what a picture shows. It takes about 20 minutes on a computer or tablet. You will see 26 pictures that start very simple and become clearer, and type what you think they show. It tests the software, not you or your memory. No name or contact details are stored with your answers, you can stop at any time, and you can have your answers deleted.

## 4. Rate the answers

```bash
cd study
python analyze.py sheet answers/*.json      # rate-1.csv and rate-2.csv, in different orders
```

Two people each fill the `mark` column of one file in any spreadsheet program, without talking about it:

| Mark | Meaning | If the picture shows a parrot |
|---|---|---|
| 2 | Names the main subject, also in other words or more generally | "parrot", "a colorful bird" |
| 1 | Only the scene, or something related | "an animal", "a jungle" |
| 0 | Wrong, or "don't know" | "a flower" |

Ignore spelling. The files show neither the condition nor how forgotten the picture was.

```bash
python analyze.py agree                     # agreement, and settle.csv for the differences
```

Fill the marks in `settle.csv` together.

## 5. Results

```bash
python analyze.py report answers/*.json
```

Only the three differences from `remove` are findings. With 16 people, a difference below about 8 points will often be missed, so do not write "no difference"; write how large a difference the interval still allows. `python analyze.py simulate` runs the whole pipeline with made-up people.

## Checks

`python study/check.py` walks through all 26 pictures in Chrome, Firefox, WebKit and two phone layouts, closes the page halfway, and feeds the saved files to the analysis. It needs Playwright. All five passed in December 2026.
