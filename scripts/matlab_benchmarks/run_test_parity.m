function run_test_parity(output_json)
% Runs upstream's oracle test suite and records what it measured: the
% MATLAB counterpart of `pytest -p spintropy._testrecord`. Walks
% test_manifest() in order, runs each test, and writes one JSON file for
% scripts/compare_tests.py to join against the Python side. Syntax:
%
%                    run_test_parity(output_json)
%
% Parameters:
%
%     output_json - absolute path of the JSON file to write
%
% Outputs:
%
%     none; writes output_json, and exits MATLAB with status 0
%
% Called as
%
%     matlab -batch "addpath('/abs/scripts/matlab_benchmarks'); ...
%                    run_test_parity('/abs/tmp/test_parity/matlab.json')"
%
% THE ARGUMENT MUST BE ABSOLUTE. This function cd's into the Spinach tree,
% because fix_path.m calls addpath(genpath('etc')) and friends with relative
% paths, so anything relative would resolve against a directory that is not
% the one you started in.
%
% WHY NOT run_tests.m
%
% Upstream's own runner is close to what is wanted and cannot be used as-is:
% it prints the per-check messages only under 'verbose', interleaved with
% whatever the tests themselves fprintf, and it error()s at the end, which
% would make `matlab -batch` exit non-zero on the very outcome this harness
% exists to tabulate. It also does not clear figures between tests -- see
% below. This is that loop with the results kept as data instead of text.
%
% WHAT IS RECORDED, AND HOW PASS AND FAIL ARE DECIDED
%
% test_close.m appends `PASS: <label>, error=<e>, tolerance=<t> -- <why>` to
% result.messages for every check that passes, and test_true.m appends
% `PASS: <label> -- <why>`. Those messages are the MATLAB side's per-check
% numbers and are recorded verbatim, unparsed -- the comparer owns the
% parsing, so there is one place where the format is understood.
%
% A FAILED CHECK DOES NOT THROW, AND THAT IS WHY THIS LOOP READS failures
%
% test_close.m and test_true.m append `FAIL: <detail>` to result.messages
% and the bare <detail> to result.failures, and RETURN. A test whose checks
% fail therefore returns normally, so a driver that took its status from
% whether feval() threw would record it as a pass, and turn the MATLAB half
% of Validation/test_parity.tsv silently green.
%
% The status here comes from result.failures, the way run_tests.m takes it:
% PASS is an empty failures cell, and nothing else.
%
% The comparer has one format asymmetry to match. A PASS message names the
% same quantity `tolerance=` that a FAIL detail names `limit=`, and four FAIL
% details carry no numbers at all -- `<label> -- size mismatch`, `<label> --
% observed value contains NaN or Inf`, `<label> -- reference value contains
% NaN or Inf` and `<label> -- comparison produced a non-finite scalar`. The
% recorded form is `FAIL: ` and arrives in messages.
%
% A THROWN ERROR IS A DIFFERENT OUTCOME AND STAYS DISTINGUISHABLE
%
% A MATLAB error inside a test is not a failed check: it is the test not
% finishing. Both are recorded as status FAIL, because FAIL and PASS are all
% the MATLAB half of this comparison is able to say -- compare_tests.py's
% _outcome() reduces every status to what upstream's own runner can express,
% and run_tests.m knows those two and nothing else. A third status invented
% here would compare unequal against every status the Python side can
% produce and book STATUS_MISMATCH on a row where the two languages agree
% the test failed. So the discriminator is a FIELD rather than a status:
% `exception` carries the MATLAB error message and is empty on every path
% that did not throw.
%
% This diverges from run_tests.m, whose catch branch pushes err.message onto
% result.failures and then joins the lot into result.error, so upstream's
% `error` shows the recorded check failures AND the exception. Here the throw
% path leaves `failures` as the test recorded it and `error` as the exception
% alone, which is what keeps compare_tests.py's contradiction check -- it
% compares the length of `failures` against the count of FAIL messages --
% from firing on every throwing test. Nothing is lost: the recorded details
% are in `messages` and in `failures`, and compare_tests.py does not parse
% `error` at all.
%
% THE CHECKS RECORDED BEFORE A THROW ARE RECOVERED, NOT LOST
%
% test_record.m is a persistent singleton that test_close and test_true
% update after every check, so the record survives the pass-by-value boundary
% that the stack unwind destroys.
%
% This driver primes it before each test with a blank record naming that
% test, exactly as run_tests.m does, and its catch branch retrieves what
% survived. THE PRIMING IS NOT OPTIONAL. The singleton is not cleared
% between tests, so without it a test that throws before its first check
% would be reported carrying the PREVIOUS test's messages, and the very
% first test to throw would retrieve an empty persistent instead of a
% structure.
%
% FIGURES ARE CLEARED BETWEEN TESTS, AND THIS IS NOT COSMETIC
%
% Several tests count the open figures around a plotting call. Upstream runs
% them in one session with no clearing, so a test that leaves a figure open
% changes the answer for a later one: ctrl_trajan leaves figure 1 open, as
% ctrl_trajan.m itself does, and the sparse/polyadic overload suite four
% tests later asserts that spy() opened a new figure -- which it does not,
% because spy draws into the current one. The Python suite clears figures
% between tests with an autouse fixture in src/spintropy/tests/conftest.py.
% The same clearing has to happen here or the two sides are not running the
% same suite.
%
% THE JSON SAYS WHICH MATLAB RAN THE SUITE
%
% Beside `tests` it carries two fields: `matlab_release`, the release MATLAB
% reports (matlabRelease.Release, 'R2025b' say), and `release_shim`, true when
% spinach_fix_path.m had to answer upstream's R2026a release check for an
% older MATLAB. This file records the two facts and composes nothing:
% compare_tests.py composes the label from them, R2026a or R2025b+shim, as the
% batch runner composes ledger field 13, and writes it to the matlab_release
% column of Validation/test_parity.tsv.
%
% angus.robertson@chem.lu.se

% Where Spinach itself lives, derived from this file rather than assumed, so
% the harness survives a move of the repository.
this_dir = fileparts(mfilename('fullpath'));
proj_dir = fileparts(fileparts(this_dir));
spinach_dir = fullfile(proj_dir, 'Spinach-main-live');
tests_dir = fullfile(spinach_dir, 'tests');

% One computational thread, matching OMP_NUM_THREADS=1 on the Python side, so
% the elapsed times in the two JSON files describe the same machine.
maxNumCompThreads(1);
serialise_parfor();

% Spinach's own setup, which must run from inside the Spinach tree because
% fix_path.m calls addpath(genpath('etc')) and friends -- relative paths.
% Through spinach_fix_path.m, which adds the release shim on a MATLAB older
% than upstream's R2026a floor, so that a site whose newest MATLAB is R2025b
% runs the reference without editing it; see that file. Whether it
% had to is kept for the JSON.
old_dir = pwd();
cd(spinach_dir);
shim_active = spinach_fix_path();

% Proof that the path picked up the LIVE tree and not a stale one, by the
% same check run_example.m makes: kfigure exists only in Spinach-main-live.
if isempty(which('kfigure'))
    error('run_test_parity:wrongTree', ...
          ['Spinach loaded from %s but kfigure is not on the path. That ' ...
           'function exists only in the live tree, so this is the frozen ' ...
           'snapshot or a broken checkout.'], spinach_dir);
end

% The test suite's own paths, exactly as run_tests.m adds them
addpath(tests_dir);
addpath(fullfile(tests_dir, 'lib'));
addpath(genpath(fullfile(tests_dir, 'kernel')));
addpath(genpath(fullfile(tests_dir, 'interfaces')));

% Proof that the test library on the path is the one that RECORDS a failed
% check rather than throwing it. test_record.m arrived with that change, so
% its absence means result.failures does not exist either, and the status
% would silently come out of the old throw-or-not question -- which reads a
% failed check as a pass. Refusing here is the only place that can tell the
% difference; every later step would look perfectly healthy.
if isempty(which('test_record'))
    error('run_test_parity:oldTestLib', ...
          ['test_record is not on the path after adding %s. This driver ' ...
           'decides PASS from result.failures, which upstream added to the ' ...
           'test library alongside test_record; without it every recorded ' ...
           'check failure would be reported as a pass.'], ...
          fullfile(tests_dir, 'lib'));
end

manifest = test_manifest();
n_tests = numel(manifest);
n_threw = 0;
fprintf(1, 'running %d tests from test_manifest()\n', n_tests);

% Preallocate so the struct array has one shape throughout
results = repmat(struct('key', '', 'id', '', 'name', '', 'status', '', ...
                        'elapsed_s', 0, 'error', '', 'exception', '', ...
                        'messages', {{}}, 'failures', {{}}), 1, n_tests);

for n = 1:n_tests

    % Give this test the empty figure registry its own MATLAB run would get
    close('all', 'force');

    % The FUNCTION name is the join key, not the manifest id. The id looks
    % like the obvious one and is not: it is hand-written in test_manifest()
    % rather than derived from the path, and can disagree with the filename,
    % so joining on it would silently drop such tests. It is recorded beside
    % the key because it is what upstream's own runner prints.
    results(n).key = manifest(n).function;
    results(n).id = manifest(n).id;
    results(n).name = manifest(n).name;

    % Prime upstream's persistent record with a blank one naming THIS test,
    % exactly as run_tests.m does. It is what makes the catch branch below
    % able to report the checks completed before an error, and what stops it
    % reporting the previous test's when there were none.
    test_record(new_test_result(manifest(n).id, manifest(n).name, ''));

    threw = false;
    t0 = tic;
    try
        result = feval(manifest(n).function);
    catch err
        threw = true;
        n_threw = n_threw + 1;
        results(n).exception = err.message;

        % What this test had recorded before the error, which the stack
        % unwind would otherwise have destroyed along with its result
        result = test_record([]);
    end
    results(n).elapsed_s = toc(t0);

    % Whatever the test recorded, by whichever of the two paths reached here
    results(n).messages = extract_messages(result);
    [failures, readable] = extract_failures(result);
    results(n).failures = failures;

    % The status, in the order the outcomes matter. A thrown error comes
    % first because it is the test not finishing, which says more than the
    % checks it managed on the way; an unreadable result is a FAIL because it
    % is not evidence of a pass; and PASS is an empty failures cell only.
    if threw
        results(n).status = 'FAIL';
        results(n).error = results(n).exception;
    elseif ~readable
        results(n).status = 'FAIL';
        results(n).error = ['the test returned a value with no readable ' ...
                            'failures cell, so its outcome is unknown'];
    elseif isempty(failures)
        results(n).status = 'PASS';
        results(n).error = '';
    else
        results(n).status = 'FAIL';
        results(n).error = strjoin(failures, '; ');
    end

    fprintf(1, '%s\t%s\t%.3f s\n', results(n).status, results(n).id, results(n).elapsed_s);
end

close('all', 'force');
cd(old_dir);

% The release and the shim travel beside the tests (see the header)
payload = struct('matlab_release', char(matlabRelease.Release), 'release_shim', shim_active, ...
                 'tests', {results(:)});
write_text(output_json, jsonencode(payload));

% A failure by a thrown MATLAB error is counted separately from one by a
% recorded check, because they are different outcomes and only the second is
% a statement about the physics. The throws are counted in the loop rather
% than from {results.exception}: `exception` carries err.message, and an
% error whose message is empty would be indistinguishable there from a test
% that never threw.
n_pass = sum(strcmp({results.status}, 'PASS'));
fprintf(1, ['MATLAB oracle suite: %d passed, %d failed of which %d threw a ' ...
            'MATLAB error, wrote %s\n'], ...
        n_pass, n_tests - n_pass, n_threw, output_json);

% Always zero. A failing test is the DATA this harness collects, not an
% error in collecting it, and a non-zero exit here would stop the shell
% script before it ever reached the comparison.
exit(0);

end


function messages = extract_messages(result)
% The per-check messages, defensively.
%
% Every test builds its result with new_test_result(), so the field is always
% there -- but a test that returned something else would otherwise take down
% the whole run at the point of indexing rather than being reported as the
% one odd test it is.
%
% isscalar() comes before isfield() because on a non-scalar struct array
% `result.messages` expands as a comma-separated list, which would call the
% iscell() guard with as many arguments as the array has elements and error
% where it was meant to protect (not measured). Every test builds its result
% with new_test_result(), so the guard is not expected to fire.

if isstruct(result) && isscalar(result) && ...
   isfield(result, 'messages') && iscell(result.messages)
    messages = result.messages(:)';
else
    messages = {};
end

end


function [failures, readable] = extract_failures(result)
% The details of the checks that did not pass, and whether they could be read.
%
% new_test_result.m gives every result a `failures` cell that stays empty
% while every check passes, so its emptiness is what decides PASS. That makes
% an UNREADABLE result different in kind from an empty one, which is why this
% returns the two separately: handing back a bare {} would let a result this
% driver cannot understand book a silent pass, and the whole point of reading
% this field is that a failure must never do that.
%
% The guards are the same ones extract_messages uses, for the same reasons.

readable = isstruct(result) && isscalar(result) && ...
           isfield(result, 'failures') && iscell(result.failures);

if readable
    failures = result.failures(:)';
else
    failures = {};
end

end


function serialise_parfor()
% Stop parfor from opening a pool, the counterpart of SPINTROPY_SERIAL=1.
%
% THIS IS ONE OF TWO DOORS, AND IT IS NOT THE ONE THE TESTS USE.
%
% Many tests build their spin system with tests/lib/test_spin_system.m,
% which calls create() -- so create.m's explicit parpool() IS reachable from
% this suite. A grep of the test files alone says otherwise and is wrong:
% the call is in the shared fixture, not in the tests.
%
% What holds it down is upstream's own doing, one line above the create()
% call: test_spin_system.m sets sys.parallel={'local',1}, so create.m runs
% parpool(c,1) and the pool has exactly ONE worker. With IdleTimeout Inf it
% is reused rather than recreated, so the run peaks at 2 processes.
%
% This setting closes the OTHER door, which upstream does leave open:
% hamiltonian.m calls ticBytes(gcp), and a bare gcp() creates a pool. With
% AutoCreate false, gcp returns an empty pool object, as MATLAB's gcp
% documentation states; with it true, measured in R2025b under a 4-CPU
% mask, gcp started a pool of 4 workers, one per CPU in the mask. So the
% CPUs the run is given remain the real cap, and this setting is what stops
% a second pool appearing beside the fixture's.
%
% Guarded: the setting only exists with the Parallel Computing Toolbox, and
% a box without it is a legitimate configuration, not an error.

try
    settings = parallel.Settings;
    settings.Pool.AutoCreate = false;
catch err
    fprintf(2, 'note: could not disable automatic pool creation (%s)\n', err.message);
end

end


function write_text(path, text)
% Write a string to a file, failing loudly if it cannot be written.

[fid, msg] = fopen(path, 'w');
if fid == -1
    error('run_test_parity:cannotWrite', 'could not open %s for writing: %s', path, msg);
end
fprintf(fid, '%s', text);
fclose(fid);

end
