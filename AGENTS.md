# Repository workflow

Work directly in this repository. The publication branch is main and its remote is origin. Use git ls-files to see which paths are published. New files require an explicit decision to include them.

After each independent change, inspect the diff, run the relevant checks, and commit the task's files with a descriptive message. Preserve unrelated changes and existing staged work. Read-only tasks do not require a commit.

Push completed commits to origin/main and verify the remote revision. Report the commit hash and validation results, including any push failure. The local macOS sync job also checks for manually saved changes to tracked files once per minute while the user is logged in. It pauses when the index contains staged changes or a Git operation is in progress.
