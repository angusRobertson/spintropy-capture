# shellcheck shell=bash
# What a MATLAB run leaves in the vendored mirror, Spinach-main-live/, and what
# is done about each kind. Sourced by scripts/run_test_parity.sh, which runs
# upstream's oracle tests under MATLAB from the mirror itself, and by any runner
# that runs examples from the mirror. The one-off sweep needs none of it: it
# runs each example on a copy of Spinach in its job's scratch
# (scripts/submit/slurm/oneoff.sbatch).
#
# The mirror is the reference the port is diffed against, and stays as upstream
# wrote it: `git -C Spinach-main-live status --porcelain` prints nothing, and a
# dirty mirror cannot be fast-forwarded to a new upstream release. A MATLAB run
# writes into it all the same:
#
#   UNTRACKED FILES. Spinach's caching functions save beside their own .m, so
#     sle_operators.m leaves sle_operators_rank_*.mat in kernel/cache/. REMOVED
#     when the run ends, if the run added them: each is regenerated on demand
#     by the function that wrote it.
#   TRACKED FILES. An example that saves into its own folder, by save() or
#     savefig(), overwrites a file upstream tracks there. The corpus is run
#     from working roots of its own, so none of those should reach the mirror.
#     If a tracked file changes anyway it is NEVER restored here, because the
#     mirror is the reference and a restore would hide the fault: the run ends
#     with a "mirror modified at" stop record, for a person to read.
#   scratch/spinach_job_<id>. create.m makes one on EVERY call, under the
#     mirror's scratch/, which upstream's scratch/.gitignore ignores whole, so
#     no listing of untracked files sees it, and they pile up.
#     REMOVED when the run's own output names it -- create.m prints
#     "job identifier: <id>" -- and the rest only REPORTED. A diff of scratch/
#     before and after would also delete a concurrent run's live job storage,
#     because /home is shared by every node, and a create() run with
#     sys.output='hush' names nothing, so its directory cannot be told from
#     such a one. What nothing names is counted (unnamed=<n>), for a person to
#     delete between runs, when no MATLAB job is running and none of it can be
#     a live pool's storage.
#
# Every function takes explicit arguments, and none reads stdin: grep with no
# file operand reads stdin, and a runner whose glob matched nothing hands a
# function no file at all, so each function that takes files returns 0 at once
# when it is given none.
#
# A tracked file that was already modified when the run began is not checked
# again: the run did not change it, and a stop record naming it would blame the
# run for an edit made before it. Nor is an untracked file that was already
# there removed. Both are ANNOUNCED instead: mirror_guard_begin prints a WARNING
# naming them, because the run then computes from a tree that is not upstream's,
# and the leftovers of a run that could not finish would otherwise pass every
# later run unseen.
#
# The listings are NUL-separated, because git quotes a name with a space or a
# non-ASCII byte in its line output, and `rm` given the quoted form removes
# nothing. And they are CHECKED: a failed listing would read as "nothing was
# untracked", and the cleanup would then delete every untracked file in the
# mirror. So nothing is removed or checked against a start that was not listed
# in full, which mirror_guard_begin records as STATE/begun. --no-optional-locks
# keeps git off the index lock, which other sessions share.


# mirror_guard_begin <mirror> <state>
# Record in <state> what the mirror holds before a run writes into it:
#   untracked-before   its untracked files, NUL-separated
#   tracked-before     its tracked files that already differ from HEAD,
#                      NUL-separated
#   jobs-before        its scratch/spinach_job_* directories, one per line
# and, only when all three listings succeeded, the marker <state>/begun, which
# every other function reads before it removes or checks anything. Returns 0
# when the marker is written, 1 otherwise. When the mirror already differs from
# HEAD, or already holds untracked files, it says so on stderr, with the count
# and up to three names of each, and still begins: the run computes from that
# tree, and what the end of the run checks and removes is only what changes
# after this point.
mirror_guard_begin() {
    local mirror="$1" state="$2" prefix mirror_name listing_kind listed_path shown_paths
    local listed_paths=() modified_lines=()
    # Both arguments: git -C "" answers for the current directory's repository
    [ -n "$mirror" ] && [ -n "$state" ] || return 1
    mkdir -p "$state" || return 1
    # A marker left in <state> by an earlier run stands for nothing now
    rm -f -- "$state/begun" "$state/untracked-restored"
    # The mirror must be a repository's own top level: on a directory inside
    # another repository, git answers for the enclosing one
    prefix=$(git --no-optional-locks -C "$mirror" rev-parse --show-prefix) || return 1
    [ -z "$prefix" ] || return 1
    # The untracked files, as mirror_guard_untracked_restore lists them again
    git --no-optional-locks -C "$mirror" ls-files -z --others --exclude-standard \
        > "$state/untracked-before" || return 1
    # The tracked files changed already, which this run cannot have changed
    git --no-optional-locks -C "$mirror" diff --name-only -z HEAD -- \
        > "$state/tracked-before" || return 1
    # The job storage directories that exist already
    find "$mirror/scratch" -mindepth 1 -maxdepth 1 -type d -name 'spinach_job_*' -printf '%f\n' \
        > "$state/jobs-before.unsorted" || return 1
    LC_ALL=C sort -- "$state/jobs-before.unsorted" > "$state/jobs-before" || return 1
    # What was modified before this run, by kind: its count, and up to three of its names
    for listing_kind in tracked untracked; do
        mapfile -d '' -t listed_paths < "$state/$listing_kind-before"
        [ "${#listed_paths[@]}" -gt 0 ] || continue
        shown_paths=""
        for listed_path in "${listed_paths[@]:0:3}"; do
            shown_paths="${shown_paths:+$shown_paths, }$listed_path"
        done
        if [ "${#listed_paths[@]}" -gt 3 ]; then
            shown_paths="$shown_paths, and $(( ${#listed_paths[@]} - 3 )) more"
        fi
        if [ "$listing_kind" = tracked ]; then
            modified_lines+=("  ${#listed_paths[@]} tracked file(s) differ from HEAD: $shown_paths")
        else
            modified_lines+=("  ${#listed_paths[@]} untracked file(s): $shown_paths")
        fi
    done
    # A mirror modified already is said aloud: the run computes from it, and its end sees only what changes after now
    if [ "${#modified_lines[@]}" -gt 0 ]; then
        mirror_name="${mirror%/}"
        mirror_name="${mirror_name##*/}"
        {
            echo "WARNING: $mirror_name was already modified when this run began, so the run computes from a tree that is not upstream's:"
            printf '%s\n' "${modified_lines[@]}"
            echo "  nothing here restores or removes them, and the end of the run checks only what changes after now: read git -C $mirror_name status"
        } >&2
    fi
    # All three listings stand: the start is known
    : > "$state/begun"
}


# mirror_guard_untracked_restore <mirror> <state>
# Remove every untracked file of the mirror that is new since
# mirror_guard_begin, and say so for each. Without <state>/begun it removes
# nothing and says so, because every untracked file would then look new. It
# runs once per run: a later call finds <state>/untracked-restored and returns.
mirror_guard_untracked_restore() {
    local mirror="$1" state="$2" mirror_name stray
    mirror_name="${mirror%/}"
    mirror_name="${mirror_name##*/}"
    # No mirror, or no listing from the start: nothing can be told new
    if [ -z "$mirror" ] || [ ! -f "$state/begun" ]; then
        echo "WARNING: no listing of $mirror_name's untracked files from the start of this run, so nothing it added there was removed; read git -C $mirror_name status" >&2
        return 0
    fi
    # Once per run
    [ -f "$state/untracked-restored" ] && return 0
    # The untracked files now, checked: a failed listing removes nothing
    if ! git --no-optional-locks -C "$mirror" ls-files -z --others --exclude-standard \
        > "$state/untracked-after"; then
        echo "WARNING: could not list $mirror_name's untracked files; nothing was cleaned up." >&2
        return 0
    fi
    : > "$state/untracked-restored"
    # Each path new since the start, removed and then checked gone
    while IFS= read -r -d '' stray; do
        if rm -f -- "$mirror/$stray" && [ ! -e "$mirror/$stray" ]; then
            echo "  removed from the mirror: $stray"
        else
            echo "WARNING: could not remove $stray from $mirror_name" >&2
        fi
    done < <(LC_ALL=C comm -z -13 <(LC_ALL=C sort -z -- "$state/untracked-before") \
                                  <(LC_ALL=C sort -z -- "$state/untracked-after"))
}


# mirror_guard_tracked_check <mirror> <state>
# The tracked files of the mirror that changed since mirror_guard_begin.
#   none     prints nothing, returns 0
#   some     prints the stop record on stdout and returns 1. Its first line is
#            at column 0, "mirror modified at <time>", and the rest indented,
#            the shape of every record in a runner's stop file, where a record
#            begins at column 0. It restores nothing.
#   unknown  without <state>/begun, or when git fails: a WARNING on stderr,
#            NOTHING on stdout, and 2, so that a caller can never append an
#            empty or garbled record to a stop file.
mirror_guard_tracked_check() {
    local mirror="$1" state="$2" mirror_name changed_path record_time shown_paths
    local changed_paths=()
    mirror_name="${mirror%/}"
    mirror_name="${mirror_name##*/}"
    # No mirror, or no listing from the start: a change made before the run cannot be told apart
    if [ -z "$mirror" ] || [ ! -f "$state/begun" ]; then
        echo "WARNING: no listing of $mirror_name's changed tracked files from the start of this run, so they were not checked" >&2
        return 2
    fi
    # The tracked files that differ from HEAD now, checked
    if ! git --no-optional-locks -C "$mirror" diff --name-only -z HEAD -- \
        > "$state/tracked-after"; then
        echo "WARNING: could not list $mirror_name's changed tracked files, so they were not checked" >&2
        return 2
    fi
    # This run's changes: changed now, and not at the start
    while IFS= read -r -d '' changed_path; do
        changed_paths+=("$changed_path")
    done < <(LC_ALL=C comm -z -13 <(LC_ALL=C sort -z -- "$state/tracked-before") \
                                  <(LC_ALL=C sort -z -- "$state/tracked-after"))
    [ "${#changed_paths[@]}" -gt 0 ] || return 0
    # Up to three of them by name, and how many more
    shown_paths=""
    for changed_path in "${changed_paths[@]:0:3}"; do
        shown_paths="${shown_paths:+$shown_paths, }$changed_path"
    done
    if [ "${#changed_paths[@]}" -gt 3 ]; then
        shown_paths="$shown_paths, and $(( ${#changed_paths[@]} - 3 )) more"
    fi
    # The stop record
    printf -v record_time '%(%Y-%m-%dT%H:%M:%S%z)T' -1
    printf 'mirror modified at %s\n' "$record_time"
    printf '  %d tracked file(s) of %s/ changed during this run: %s\n' \
        "${#changed_paths[@]}" "$mirror_name" "$shown_paths"
    printf '  the mirror is the reference, so nothing here restores it: read git -C %s diff --stat\n' \
        "$mirror_name"
    return 1
}


# spinach_job_ids <file>... -> the job identifiers the files name, one per
# line, sorted and unique. Only create.m's own line counts, in either of its
# two forms,
#   [... > create ]  job identifier: f3bf55a33a282fd8ac2998f5b880d060
#   [... > create ]           > job identifier:   <id>     (a pool reused)
# and only exactly 32 lowercase hex digits after it, which is what md5_hash.m
# prints: an identifier becomes part of a path that is deleted, so a longer,
# shorter or upper-case token, or one holding a '/', never does. Returns 0 at
# once when it is given no file, rather than read stdin.
spinach_job_ids() {
    [ "$#" -gt 0 ] || return 0
    grep -ahoE 'job identifier: +[0-9a-f]{32}([^0-9a-f]|$)' -- "$@" 2>/dev/null \
        | grep -oE '[0-9a-f]{32}' | LC_ALL=C sort -u
}


# spinach_job_remove <mirror> <file>...
# Remove the job storage directories the files name,
# <mirror>/scratch/spinach_job_<id>, and print how many went. Only a real
# directory is removed, never a link of that name. Returns 0 at once when it is
# given no file, rather than read stdin.
spinach_job_remove() {
    local mirror="$1" job_id job_dir removed_count=0
    shift
    [ "$#" -gt 0 ] || return 0
    # Each named directory that is there, removed and then checked gone
    while IFS= read -r job_id; do
        job_dir="$mirror/scratch/spinach_job_$job_id"
        if [ -d "$job_dir" ] && [ ! -L "$job_dir" ]; then
            if rm -rf -- "$job_dir" && [ ! -e "$job_dir" ]; then
                removed_count=$(( removed_count + 1 ))
            else
                echo "WARNING: could not remove $job_dir" >&2
            fi
        fi
    done < <(spinach_job_ids "$@")
    echo "removed $removed_count job storage director(ies)"
}


# spinach_job_report <mirror> <state> [<file>...]
# Say what is left of the job storage, and delete nothing:
#   SPINACH_JOB_STORAGE named=<n> left_named=<k> unnamed=<u>
# named       the identifiers the files name (none when no file is given);
# left_named  those of them whose directory is still there;
# unnamed     the directories new since mirror_guard_begin that no file names:
#             a concurrent MATLAB run's live job storage, or a create() run with
#             sys.output='hush', which prints no identifier. Up to five of them
#             are listed by name.
# Without <state>/begun there is no "new since", and it says so instead.
spinach_job_report() {
    local mirror="$1" state="$2" mirror_name named_count left_named unnamed_dir shown_dirs
    local unnamed_dirs=()
    shift 2
    mirror_name="${mirror%/}"
    mirror_name="${mirror_name##*/}"
    # No listing from the start: nothing can be told new
    if [ ! -f "$state/begun" ]; then
        echo "SPINACH_JOB_STORAGE unknown (no listing from the start of the run)"
        return 0
    fi
    # The directories the files name, by their full names
    if [ "$#" -gt 0 ]; then
        spinach_job_ids "$@" | sed 's/^/spinach_job_/' | LC_ALL=C sort -u > "$state/jobs-named"
    else
        : > "$state/jobs-named"
    fi
    # The directories there now
    if ! find "$mirror/scratch" -mindepth 1 -maxdepth 1 -type d -name 'spinach_job_*' -printf '%f\n' \
        > "$state/jobs-now.unsorted"; then
        echo "SPINACH_JOB_STORAGE unknown (could not list $mirror_name/scratch)"
        return 0
    fi
    LC_ALL=C sort -- "$state/jobs-now.unsorted" > "$state/jobs-now"
    # The three counts
    named_count=$(wc -l < "$state/jobs-named")
    left_named=$(LC_ALL=C comm -12 "$state/jobs-now" "$state/jobs-named" | wc -l)
    mapfile -t unnamed_dirs < <(LC_ALL=C comm -23 "$state/jobs-now" "$state/jobs-before" \
                                | LC_ALL=C comm -23 - "$state/jobs-named")
    echo "SPINACH_JOB_STORAGE named=$named_count left_named=$left_named unnamed=${#unnamed_dirs[@]}"
    # What no file names stays where it is, five of it listed so that a person can find it
    # TODO: 63b61c431aca9ec9b7e8f0
    if [ "${#unnamed_dirs[@]}" -gt 0 ]; then
        shown_dirs=""
        for unnamed_dir in "${unnamed_dirs[@]:0:5}"; do
            shown_dirs="${shown_dirs:+$shown_dirs }$unnamed_dir"
        done
        if [ "${#unnamed_dirs[@]}" -gt 5 ]; then
            shown_dirs="$shown_dirs, and $(( ${#unnamed_dirs[@]} - 5 )) more"
        fi
        echo "  left in place, unnamed by this run's output (a concurrent MATLAB run's live job storage, or a create() run with sys.output='hush'): $shown_dirs"
    fi
}
