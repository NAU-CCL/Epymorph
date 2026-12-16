# Contributing to epymorph

epymorph is open source software and we welcome your contributions and feedback.

For general inquiries please contact us via email at Epymorph@nau.edu

You can contribute directly to the codebase by [submitting Issues](https://github.com/NAU-CCL/Epymorph/issues)
if you encounter bugs. Please provide as much descriptive detail as you can. You
might include code samples, error messages, input data, information about your
operating system and Python version, and anything else that may be relevant.

We are also happy to consider [Pull Requests](https://github.com/NAU-CCL/Epymorph)
to resolve existing project Issues.

## Contributing code

If you'd like to find an issue to work on, the best place to start is the GitHub
Issues page. We try to label issues to indicate whether they are suitable for
new contributors or might require more experience or decisions about project
design and priorities.

- **Contributors Welcome** marks well-defined issues that would be great for new
  contributors. [Browse open issues labeled Contributors Welcome.](https://github.com/NAU-CCL/Epymorph/issues?q=is%3Aissue+is%3Aopen+label%3A%22Contributors+Welcome%22)
- **For Maintainers** marks work the core team plans to lead, possibly because
  scope is large, ill-defined, or involves complex design decisions. However you
  are still welcome to join the conversation in the issue's thread to share your
  own relevant use-cases, examples, ideas, etc.

Issues that aren't labeled with either of these may exist in a gray area, and
may be more suitable to domain experts or seasoned users of epymorph. This
doesn't exclude outside contribution, but it means the discussion and review
process may be more involved. It might be best to discuss your proposed approach
with the maintainer team prior to getting started on such an issue.

Please avoid picking up an issue that has been assigned to a specific user.

Additionally, please avoid adding or changing package dependencies, tools,
workflows, or configuration settings to the project without discussing with the
maintainer team first. We reserve the right to reject contributions on these
grounds, in the interest of keeping the project as slim and stable as possible.

### Submitting a pull request

See the section below for instructions on setting up your development
environment so you can work on your change. Follow the project's coding style
and docstring formatting conventions as best you can. (We don't have a formal
guide for this yet, but take a look at the surrounding code for starters.)
Please include unit tests, when relevant. An ideal PR focuses on a single,
well-defined change affecting a minimal set of files.

Before submitting your PR, please run these checks locally. This helps ensure
your code is formatted consistently, that it passes basic linting checks, and
that there are no failed tests in the primary test suite.

```bash
uv run ruff check --no-fix .
uv run ruff format --check
uv run pytest tests/fast
```

When ruff and pytest report no issues, your code is ready for submission. Follow
GitHub's standard process for submitting a pull request from your fork. In the
PR description, please include 1) a brief description of the issue being
addressed, 2) a link to that issue, 3) how your change addresses it, and 4) what
steps did you follow to verify the fix or new feature?

The maintainer team will attempt to review your PR within a reasonable
timeframe, and we may have feedback requiring additional revision cycles.

## Setting up your development environment

A correctly-configured development environment is critical for contributing code
to the project. For epymorph, that includes the following pieces:

- the epymorph git repository, cloned to your development machine,
- the Python project management software **uv** from Astral,
- a python runtime of an appropriate version,
- a virtual environment with dependencies installed, and
- **ruff** for code formatting and linting.

Of course you can choose to use an IDE (integrated development environment) of
your choice, or none at all. We tend to use VS Code (which is a good way to 
start if you don't have your own preferences) so our recommended setup is as
follows:

1. [Install **uv**.](https://docs.astral.sh/uv/)
1. [Install **VS Code**.](https://code.visualstudio.com/)
1. [Clone the **epymorph** git repository.](https://github.com/NAU-CCL/Epymorph)
1. Open the project folder in VS Code.
1. Install the recommended extensions (which include Python, Jupyter, and ruff).
1. Open a terminal in VS Code (which should open a shell in the project folder)
and run `uv sync`; this will create a virtual environment and install epymorph's
dependencies (including dev dependencies). Additionally if you don't already
have python installed, uv will install a suitable version for you.
1. VS Code may enable the new virtual environment automatically, but it may not.
You can run the "Python: Select Interpreter" command from VS Code's command
palette to be sure. You want to select the virtual environment in the project's
".venv" folder.

That's it! In the terminal, you can run the command `uv run epymorph --help` to
check that epymorph has been successfully installed. You should see a
description of epymorph's command-line interface.

The included VS Code settings configure the editor to run linting checks and
auto-format the code on file save. You should verify that this is true! Make a
trivial change to a python code file, like adding some blank lines, and save the
file. The formatter should fix the file to remove the extraneous blank lines. If
it doesn't, double check your configuration. We require a strict auto-formatter
in order to maintain a clean and readable change history and avoid unnecessary
merge conflicts in contributions.

### Configuring epymorph

epymorph developers using VS Code will find it convenient to create a `.env`
file in the project root for providing configuration values (i.e., environment
variables; as noted in the README).

For example, `USAGE.ipynb` fetches data from the US Census and you'll need to
provide an API key for that to work.

First [request an API key from the Census](https://api.census.gov/data/key_signup.html).
Once you have the key (a sequence of letters and numbers), create a file named
`.env` in the root of the epymorph project containing these contents (for
example, assuming the key is "abcd1234"):

```
CENSUS_API_KEY=abcd1234
```

You may need to reload VS Code first, but otherwise the values in this file will
be used automatically. Of course you can set other environment variables here as
well.

## Releases and versioning

This section describes our processes for release management and versioning.

epymorph uses three-part versions such as `1.2.3` and adheres to semantic
versioning. The most significant change since the previous stable release
determines the next version.

- **Major:** `1.2.3` to `2.0.0` for breaking changes, such as removing a
  documented API, major new features or refactoring, or dropping support for a
  Python version.
- **Minor:** `1.2.3` to `1.3.0` for backward-compatible changes that introduce
  a new capability or substantially extend an existing one.
- **Patch:** `1.2.3` to `1.2.4` for backward-compatible fixes and small,
  optional extensions to existing functionality. An optional argument that
  supports a fix and preserves behavior for existing callers can qualify as a
  patch.

Compatibility applies to documented Python APIs, command-line interfaces, and
data formats. Consider changes to simulation behavior as well as code
interfaces. A bug fix can change numerical results; describe such changes in
the release notes so users can assess their impact.

### Pre-releases

Use beta releases to share work for testing, and release candidates when
preparing a stable release. For example:

`2.0.0b1` -> `2.0.0b2` -> `2.0.0rc1` -> `2.0.0`

Pre-releases may include breaking changes between versions; call these out in
the release notes.

### Tagging release versions

All release versions must be tagged in the git repository. Use the normalized
Python version with a `v` prefix for release tags: e.g., `v2.0.0b1` or
`v2.0.0`. Pushing a `v` tag starts the production release workflow, including
for pre-release versions. To perform a TestPyPI rehearsal, see
[Rehearsing a release](CONTRIBUTING.md#rehearsing-a-release).

Python tools treat spellings such as `2.0.0-beta1` and `2.0.0b1` as the same
version; using the normalized form in tags keeps release artifacts and
automation consistent.

### Version release checklist

Pre-release tasks:

1. Ensure all intended PRs/commits are merged to `main`
2. Ensure your local main is up to date: `git pull origin main`
3. Check for linting issues: `uv run ruff check --no-fix .`
4. Check for formatting issues: `uv run ruff format --check`
5. Check for data export issues: `uv run scripts/data_exports.py`
6. Check for dependency issues: `uv run scripts/dep_check.py`
7. Check fast tests: `uv run pytest tests/fast`
8. Check slow tests: `uv run pytest tests/slow`
9. Review docstrings for accuracy (especially anything new)
10. Check for doc build issues: `uv run mkdocs build`
11. Run numerical consistency checks including the release candidate branch
12. Add and commit the release notes to `CHANGELOG.md` under an exact
    `## [X.Y.Z] - YYYY-MM-DD` heading

Release process:

1. Create the version tag, e.g.: `git tag v1.2.0`
2. Push the tag (to trigger the release workflow), e.g.: `git push origin v1.2.0`
3. Monitor GitHub Actions release workflow (`release.yml`)
4. Confirm the GitHub Release appears at https://github.com/NAU-CCL/Epymorph/releases
5. Confirm the PyPI release appears at https://pypi.org/project/epymorph/
6. Verify pip install epymorph==1.2.0 works in a clean environment
   (or trigger the installation matrix workflow)

Post release tasks:

1. Trigger a build and deploy of the documentation site to bring in the new API
   reference docs.
2. Announce the release!

### Rehearsing a release

The release workflow can be run manually, to publish to TestPyPI and create
a draft GitHub Release (which can then be manually deleted). Note: TestPyPI
uploads are public and versions cannot be reused even if deleted, so use a new
version for subsequent rehearsals.

For each rehearsal:

1. Choose an appropriate and unique test version, such as `2.0.0rc1`.
2. Prepare a commit containing the workflow and a changelog section for that
   version, such as `## [2.0.0rc1] - YYYY-MM-DD`.
3. Create and push a tag matching that exact normalized version, **without**
   a `v` prefix. (A `v`-prefixed tag triggers the production release workflow.)
4. Run the workflow against that tag (either in the GitHub Actions UI or the
   github CLI).
5. Check results in TestPyPI and the draft GitHub Release, then delete the
   draft and the test tag.
