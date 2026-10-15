# Contributing to KCCL

Contributions from the KCCL collaborators are welcome. This guide keeps
collaboration in [kccl-project/kccl](https://github.com/kccl-project/kccl) simple:

**Fork → topic branch → pull request → review → maintainer merge.**

## 1. Start with a small, focused change

Small fixes and documentation improvements can go directly into a pull request
(PR). Opening an issue first is optional. For a larger change to a shared API,
plugin interface, or collective behavior, discuss the idea briefly with the
maintainers or affected developers before investing substantial effort.

Keep each PR reasonably focused and follow the style of nearby code. Korean
or English is welcome for issues, PR descriptions, and commit messages.
English is preferred for comments in shared source files where practical.

## 2. Create a working branch

Fork `kccl-project/kccl` to your account, then create a branch for your change.
For a fresh clone, replace `YOUR_GITHUB_USERNAME` with your account name:

```bash
git clone https://github.com/YOUR_GITHUB_USERNAME/kccl.git
cd kccl
git remote add upstream https://github.com/kccl-project/kccl.git
git fetch upstream
git switch -c feature/short-description upstream/main
```

The branch name is an example; choose one that describes your work. If fork
access is unavailable, ask the repository administrator for help.

Commit the intended files and push the branch to your fork:

```bash
git add path/to/changed-file
git commit -m "Describe the change"
git push -u origin feature/short-description
```

## 3. Open a PR and share what you checked

Open a PR from your branch to **`kccl-project/kccl:main`**. A short description
of the change and any checks you ran is enough to start the discussion. You
can open a Draft PR early to ask for feedback or help with testing.

The following format is optional; use only the parts relevant to your change:

```markdown
## Summary
What changed and why?

## Checks
What did you build or test, and what were the results?
If something was not tested, briefly explain why.

## Notes (optional)
Anything the reviewer should know or help validate?
```

Choose checks appropriate to the change:

- **Documentation:** check the changed text, links, and examples.
- **Code or build changes:** run the relevant build and tests where possible.
  Build and test instructions are in [README.md](README.md).
- **Device plugins:** mention the device and SDK or fallback mode used. The
  CPU tests alone do not demonstrate that an NPU or DPU backend works.
  See the [plugin guide](docs/plugin_guide.md) for implementation details.
- **Performance changes:** if claiming an improvement, include a before/after
  comparison and enough measurement conditions to interpret it.

You do not need to test every platform or supply a full benchmark report for
every PR. If hardware or an SDK is unavailable, note that in the PR. The
maintainers and partner developers can help arrange validation. For changes
that affect execution, agree with the reviewer on the checks needed before
merge and record the outcome; unavailable tests should not be reported as passed.

Preserve existing license notices, mention any new dependencies, and keep
credentials or unrelated generated files out of the PR.

## 4. Review and merge

Ask a developer familiar with the affected component to review the PR. A
maintainer can help find the right reviewer. **At least one approving review
from someone other than the author is required.** Approval from all
three institutions is not required. Shared-interface changes may need input
from additional affected developers.

Respond to comments and push revisions to the same branch. Additional commits
are usually sufficient; a force-push is not required for normal review updates.
If you rebase your own branch, use `--force-with-lease` and let the reviewer know.
Do not force-push to upstream `main`.

Once the review and agreed checks are complete, a designated maintainer merges
the PR into `main`. Resolve any merge conflicts and ask for another look if
substantial changes were made after approval. Changes to upstream `main`,
including maintainers' own changes, go through a PR.

After merge, you can update your fork and delete the topic branch.

## Questions

Use an issue, a PR discussion, or the usual project communication channel.
It is fine to ask for help before the implementation or tests are complete.
