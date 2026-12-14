#!/usr/bin/env bash
# Passes when the pull request is by the lead maintainer, or the lead maintainer's latest review of the head commit
# is an approval. Reads REPO, PR, AUTHOR, HEAD_SHA and MAINTAINER from the environment.
set -euo pipefail

if [ "$AUTHOR" = "$MAINTAINER" ]; then
  echo "Opened by the lead maintainer."
  exit 0
fi

state=$(gh api "repos/$REPO/pulls/$PR/reviews" --paginate \
  | jq -rs --arg m "$MAINTAINER" --arg sha "$HEAD_SHA" \
    '[add[] | select(.user.login == $m and .commit_id == $sha and .state != "COMMENTED")] | last | .state // ""')

if [ "$state" = APPROVED ]; then
  echo "Approved by @$MAINTAINER at $HEAD_SHA."
  exit 0
fi
echo "::error title=Maintainer approval::@$MAINTAINER has not approved the latest commit ($HEAD_SHA)."
exit 1
