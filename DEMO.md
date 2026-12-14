# Diagnose a real IVF miss

Open [the example report](docs/race.html) locally. It reads the recorded measurements from [this workload](BENCHMARKS.md). No service needs to run.

1. Start on “compute standard deviation”. One probe examines 60 of 1,630 rows and returns two of the exact five. The missed second result belongs to list 8. That list ranks second by centroid cosine.
2. **Probe 2** recovers `statistics._mean_stdev` at a cost of 73 more candidates. Select `bz2.BZ2File.readable`. Its list ranks third. **Probe 4** is the next measured setting that reaches it. Four probes score 421 rows and recover five of five. The unexpected BZ2 result also appears in the exact list, a reminder that matching the embedding ranking does not establish task relevance.
3. Select “temporary file cleanup”. Open **Visits** for its ordered trace prefix, then **Sweep**. One probe failed the 95% gate on the test split. Eight probes reach 95% there and only 88% on tuning. The tune pick is all 16. Inspect the higher median against flat before adopting it.
4. To demonstrate the CI failure, run `vectorrace demo --out demo-check --repeats 21 --check 1`, then `echo $?`. The recorded workload returns 3 and leaves a complete artifact.

## Record in Chrome

Install Playwright as in [the verification notes](TEST_REPORT.md), Google Chrome and FFmpeg. Run from the repository root.

```sh
mkdir -p artifacts
python -m playwright install ffmpeg
python scripts/race_capture.py
python scripts/race_capture.py --video
ffmpeg -threads 1 -i artifacts/race.webm -c:v libx264 -threads 1 -preset veryfast -crf 17 -pix_fmt yuv420p -movflags +faststart artifacts/race.mp4
ffmpeg -v error -i artifacts/race.mp4 -f null -
```

## Draft for review

One probe missed 3 of the exact top 5. VectorRace showed us which list hid each result. Four probes got all 5, but scored 421 rows instead of 60.

Try your own vectors. Which miss would you gate in CI?

VectorRace by Rayan Ali + Hamzah Ali
