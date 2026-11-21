#!/bin/sh
#
# SPDX-License-Identifier: Apache-2.0
#
# See LICENSE.txt for more license information
#
# Usage: nvprune_copy.sh <object> <device link object> <output>
#
# Writes the copy of a device object that libnccl.so is linked from: the object with only its
# pre-link relocatable cubins removed. An object compiled with -rdc carries them in __nv_relfatbin
# as the input of the device link; libnccl.so would need them only for JIT linking at load time,
# when the device link has no linked image for the GPU. The copy is made by nvprune given only
# PTX targets (code=compute_NN): one for each PTX entry that cuobjdump lists in the object or, if it
# has none, one compute_NN target with no entry, so that nvprune discards all of its relocatable
# cubins. (nvprune --no-relocatable-elf is not used: from CUDA 13.2 nvprune accepts it but keeps
# the relocatable cubins.) Since this would discard any linked cubins as well, it is done only for
# objects whose device code is all in __nv_relfatbin. The copy is used only if it then has exactly
# the PTX entries of the object, in the same order, and each PTX file that cuobjdump extracts from
# it is the same as the one extracted from the object for the same entry. Otherwise the object is
# copied as is: when it has no relocatable cubins, has entries other than relocatable cubins and
# PTX (LTO IR, for example) or also a .nv_fatbin section, when the device link has no linked image
# for one of the architectures of its relocatable cubins, when a listing or the extracted PTX
# files cannot all be accounted for, or when a tool fails.
# Tools: $NVPRUNE, $CUOBJDUMP, $READELF.
LC_ALL=C
export LC_ALL
obj=$1
dlink=$2
out=$3
NVPRUNE=${NVPRUNE:-nvprune}
CUOBJDUMP=${CUOBJDUMP:-cuobjdump}
READELF=${READELF:-readelf}
tmp="$out.tmp.$$"
ptxdir="$out.ptx.$$"
trap 'rm -rf "$tmp" "$ptxdir"' EXIT
trap 'exit 1' INT TERM HUP

# Copy the object as is (with the reason, if any, on stdout).
original() {
  [ -z "$1" ] || echo "libnccl.so: using the original $obj ($1)"
  cp "$obj" "$tmp" && mv -f "$tmp" "$out" || exit 1
  exit 0
}

# Fatbin entries of a file in order, one "<kind> <arch>" line each (kind: elf, ptx, nvvm, ...).
# Fails unless every line of the listing is understood and every entry has an architecture
# sm_<number>[a|f]; with a second argument, also unless cuobjdump -lelf -lptx lists as many ELF
# and PTX files.
entries() {
  listing=$("$CUOBJDUMP" "$1" 2>/dev/null) || return 1
  files=
  if [ -n "$2" ]; then
    files=$("$CUOBJDUMP" -lelf -lptx "$1" 2>/dev/null) || return 1
  fi
  printf '%s\n--\n%s\n' "$listing" "$files" | awk -v check="$2" '
    $0 == "--" && !files { files = 1; next }
    files {
      if ($0 ~ /^ELF file +[0-9]+: [^ ]/) nelf--
      else if ($0 ~ /^PTX file +[0-9]+: [^ ]/) nptx--
      else if ($0 != "") bad = 1
      next
    }
    /^Fatbin / { if ($0 !~ /^Fatbin [a-z]+ code:$/ || kind != "") bad = 1; kind = $2; record = 1; next }
    /^arch = / {
      if (kind == "" || NF != 3 || $3 !~ /^sm_[1-9][0-9]*[af]?$/) bad = 1
      else { print kind, $3; if (kind == "elf") nelf++; if (kind == "ptx") nptx++ }
      kind = ""
      next
    }
    $0 == "" || /^=+$/ { next }
    record && (/^[A-Za-z][A-Za-z_ ]* = / || /^[a-z]+$/) { next }
    { bad = 1 }
    END { if (kind != "" || bad || (check != "" && (nelf || nptx))) exit 1 }'
}

# Extract the PTX files of a file into an empty directory: extract_ptx <file> <dir>
extract_ptx() {
  case "$1" in /*) f=$1 ;; *) f=$PWD/$1 ;; esac
  (cd "$2" && "$CUOBJDUMP" -xptx all "$f" > /dev/null 2>&1)
}

# The one file in <dir> named *.<n>.<arch>.ptx (cuobjdump's name for the n-th PTX entry).
ptx_file() {
  set -- "$1"/*."$2.$3".ptx
  [ $# = 1 ] && [ -f "$1" ] && printf '%s\n' "$1"
}

files_in() {
  k=0
  for x in "$1"/* "$1"/.*; do
    case "${x##*/}" in . | ..) ;; *) [ ! -e "$x" ] || k=$((k + 1)) ;; esac
  done
  echo "$k"
}

sections=$("$READELF" -SW "$obj" 2>/dev/null) || original "readelf failed"
case "$sections" in *" __nv_relfatbin "*) ;; *) original "" ;; esac
case "$sections" in *" .nv_fatbin "*) original "it also has .nv_fatbin" ;; esac
before=$(entries "$obj" all) || original "cuobjdump cannot list its entries"
linked=$(entries "$dlink") || original "cuobjdump cannot list the entries of $dlink"
relocatable=$(printf '%s\n' "$before" | awk '$1 == "elf" { print $2 }' | sort -u)
# The architectures of the PTX entries, in order and with repeats.
ptx=$(printf '%s\n' "$before" | awk '$1 == "ptx" { print $2 }')
[ -n "$relocatable" ] || original ""
[ -z "$(printf '%s\n' "$before" | awk 'NF && $1 != "elf" && $1 != "ptx"')" ] || original "entries other than relocatable cubins and PTX"
linked=" $(printf '%s\n' "$linked" | awk '$1 == "elf" { printf "%s ", $2 }')"
missing=
first=
for a in $relocatable; do
  case "$linked" in *" $a "*) ;; *) missing="$missing $a" ;; esac
  first=${first:-$a}
done
[ -z "$missing" ] || original "no linked image for$missing"
# Keep only the PTX entries; without PTX, a target with no entry keeps nothing.
targets=
for a in $(printf '%s\n' ${ptx:-$first} | sort -u); do
  targets="$targets --generate-code=arch=compute_${a#sm_},code=compute_${a#sm_}"
done
"$NVPRUNE" $targets "$obj" -o "$tmp" 2>/dev/null || original "nvprune failed"
after=$(entries "$tmp" all) || original "cuobjdump cannot list the entries of the copy"
[ "$after" = "$(printf '%s\n' "$before" | awk '$1 != "elf"')" ] || original "the copy does not have exactly its PTX entries"
# Compare the PTX files of the object and of the copy entry by entry: both must have one file for
# each PTX entry and nothing else.
if [ -n "$ptx" ]; then
  rm -rf "$ptxdir" && mkdir -p "$ptxdir/a" "$ptxdir/b" || original "cannot create $ptxdir"
  extract_ptx "$obj" "$ptxdir/a" || original "cuobjdump cannot extract its PTX"
  extract_ptx "$tmp" "$ptxdir/b" || original "cuobjdump cannot extract the PTX of the copy"
  n=0
  for a in $ptx; do
    n=$((n + 1))
    x=$(ptx_file "$ptxdir/a" "$n" "$a") && y=$(ptx_file "$ptxdir/b" "$n" "$a") ||
      original "no single extracted PTX file for PTX entry $n ($a)"
    cmp -s "$x" "$y"
    case $? in
      0) ;;
      1) original "the PTX of the copy differs" ;;
      *) original "cmp failed on the extracted PTX" ;;
    esac
  done
  [ "$(files_in "$ptxdir/a")" = "$n" ] && [ "$(files_in "$ptxdir/b")" = "$n" ] ||
    original "cuobjdump extracted files other than one per PTX entry"
fi
mv -f "$tmp" "$out" || exit 1
