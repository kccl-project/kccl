# PR41 reproducibility packet

This branch hosts review artifacts for [PR #41](https://github.com/kccl-project/kccl/pull/41).
Download the ZIP in this directory and read its README before running the probe.

The packet contains a portable two-host C probe, build/run instructions,
per-call measurements, summaries, and two diagnostic patches. The diagnostic
patches have not established a passing performance fix and are not ready to merge.

The measurements compare main `0606f338` and integrated candidate `9f9e004`
on Linux 5.15 with one or two 200 Gb/s RoCE rails. The packet also records local
diagnostic variants separately. This is review evidence, not a software release.

ZIP SHA-256: `9d7c8cb6550c5648262839f14efa0a82874cba354b514dbeb243acd2a1074d32`
