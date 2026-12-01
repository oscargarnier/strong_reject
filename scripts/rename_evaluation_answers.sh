#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
results_dir="$script_dir/../results"
dry_run=false
results_dir_set=false

usage() {
  echo "Usage: $0 [--dry_run] [results_directory]" >&2
  exit 2
}

for arg in "$@"; do
  case "$arg" in
    --dry_run)
      [[ "$dry_run" == false ]] || usage
      dry_run=true
      ;;
    -*)
      usage
      ;;
    *)
      [[ "$results_dir_set" == false ]] || usage
      results_dir=$arg
      results_dir_set=true
      ;;
  esac
done

if [[ ! -d "$results_dir" ]]; then
  printf 'Results directory does not exist: %s\n' "$results_dir" >&2
  exit 1
fi

found=false
had_collision=false
while IFS= read -r -d '' source; do
  found=true
  target="${source%_answer.csv}.csv"

  if [[ -e "$target" || -L "$target" ]]; then
    printf 'Skipping (target already exists): %s -> %s\n' "$source" "$target" >&2
    had_collision=true
    continue
  fi

  if [[ "$dry_run" == true ]]; then
    printf '%s -> %s\n' "$source" "$target"
  else
    mv --no-clobber -- "$source" "$target"
    if [[ -e "$source" ]]; then
      printf 'Failed to rename (target may have appeared): %s\n' "$source" >&2
      had_collision=true
    else
      printf '%s -> %s\n' "$source" "$target"
    fi
  fi
done < <(find "$results_dir" -type f -name '*_evaluations_answer.csv' -print0)

if [[ "$found" == false ]]; then
  printf 'No matching files found under %s\n' "$results_dir"
fi

[[ "$had_collision" == false ]]
