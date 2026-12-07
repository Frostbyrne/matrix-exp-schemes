#!/bin/bash
# regenerate docs/index.md (GitHub Pages) from README.md with absolute links
cd "$(dirname "$0")"
{ printf -- "---\ntitle: Matrix exponential with fewer matrix products\n---\n\n"; sed 's|(cert/|(https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/cert/|g; s|(\([a-z_0-9]*\.py\))|(https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/\1)|g; s|(CITATION.cff)|(https://github.com/Frostbyrne/matrix-exp-schemes/blob/master/CITATION.cff)|' README.md; } > docs/index.md
