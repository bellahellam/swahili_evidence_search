#!/bin/sh
# Resumable: fetches label CSVs from the SYNERGY+ authors' repo at a pinned commit.
cd "$(dirname "$0")" || exit 1
export B=https://raw.githubusercontent.com/asreview/synergy-dataset/7efde4a37bed9e8d71f19421b90eae3485184c4d
xargs -P 6 -n 1 sh -c 'f=data/labels/$(basename "$1"); [ -s "$f" ] || { curl -sf --max-time 90 -o "$f.part" "$B/$1" && mv "$f.part" "$f"; }' _ < data/label_files.txt
