#!/bin/sh
# How src/voiceguard/assets/fonts/ was made (IBM Plex Sans, SIL Open Font License, see OFL.txt).
# Subset to Latin + the rupee sign so the console stays small (~16 KB per weight) and fully offline.
# Requires: pip install fonttools brotli
for w in Regular Medium SemiBold; do
  curl -sSL -o "IBMPlexSans-$w.woff2" "https://raw.githubusercontent.com/IBM/plex/master/packages/plex-sans/fonts/complete/woff2/IBMPlexSans-$w.woff2"
  pyftsubset "IBMPlexSans-$w.woff2" --unicodes="U+0020-007E,U+00A0-00FF,U+2013-2014,U+2018-201D,U+2022,U+2026,U+20B9,U+2190-2193,U+2212,U+2264-2265,U+00D7" \
    --layout-features='kern,liga,tnum,lnum' --flavor=woff2 --output-file="src/voiceguard/assets/fonts/IBMPlexSans-$w.woff2"
done
