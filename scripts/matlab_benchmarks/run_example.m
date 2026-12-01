function run_example(example_path, plots_dir, capture_dir)
% The MATLAB counterpart of scripts/run_example.py: runs one Spinach example
% headlessly, saves whatever figures it opened, and prints its verdict and its
% body time in the shape the batch runner expects. Syntax:
%
%          run_example(example_path,plots_dir,capture_dir)
%
% Parameters:
%
%     example_path - absolute path of the example's .m file
%
%     plots_dir    - absolute path of the directory its figures are
%                    saved to, made if it does not exist, as
%                    <capture key>_fig<NNN>.png, after the files of
%                    that form an earlier run left are deleted
%
%     capture_dir  - optional absolute path of the directory its parity
%                    capture goes to; without it an instrumented example
%                    runs exactly as it always did
%
% Outputs:
%
%     none; prints
%
%         EXAMPLE_EXIT <0 or 1>
%         COMPUTE_S <seconds>
%
%     as the last two lines of stdout, and exits MATLAB with 0 on
%     success and 1 on error
%
% Called as
%
%     matlab -batch "run_example('/abs/path/example.m','/abs/path/plots')"
%     matlab -batch "run_example('/abs/path/example.m','/abs/path/plots', ...
%                                '/abs/path/Validation/matlab-data')"
%
% Before the last two lines, for each parallel pool that a call of parpool
% opened during the example (Spinach's create.m makes one), it prints
%
%     SPINTROPY_POOL_OPEN_S=<seconds>
%
% the wall time of that parpool call, through the files of pool_timing_shim/,
% so that the run's time less its own pool's opening can be read from the run
% itself. COMPUTE_S includes those seconds.
%
% The exit status makes `matlab -batch` yield a usable process exit status.
% EXAMPLE_EXIT states the same status for a MATLAB that hangs at exit:
% scripts/run_capped.py's exit watchdog (--done-pattern) kills it and takes
% that line as the verdict.
%
% EVERY ARGUMENT MUST BE ABSOLUTE. MATLAB's run() changes the working
% directory to the script's own, so anything relative resolves against a
% directory that is not the one you were in when you started.
%
% The clock covers the example body ALONE. MATLAB takes many seconds to
% start the interpreter and set up Spinach before it gets here, against a
% fraction of a second for Python, and on the examples that finish inside
% ten seconds a process-wall comparison would be very largely a measurement
% of that difference. The batch runner records process wall time as well;
% both columns are kept because they answer different questions.
%
% angus.robertson@chem.lu.se

% Where Spinach itself lives, derived from this file rather than assumed, so
% the harness survives a move of the repository.
this_dir = fileparts(mfilename('fullpath'));
proj_dir = fileparts(fileparts(this_dir));
spinach_dir = fullfile(proj_dir, 'Spinach-main-live');

% A one-off job (scripts/submit/slurm/oneoff.sbatch) runs Spinach from a copy
% of its own in the job's scratch, named by SPINTROPY_MATLAB_SPINACH_ROOT, so
% that the tables and job storage Spinach writes beside its own code never
% reach the mirror or another job. Such a job owns its allocation, so MATLAB
% keeps its own thread and pool defaults, which in R2025b were measured to
% follow the job's CPUs.
oneoff_root = getenv('SPINTROPY_MATLAB_SPINACH_ROOT');
if ~isempty(oneoff_root)
    spinach_dir = oneoff_root;
else
    % One computational thread per process, matching OMP_NUM_THREADS=1 on the
    % Python side. Without it, N batch workers each fan out to every core and
    % the measured times describe contention rather than the examples.
    maxNumCompThreads(1);
    serialise_parfor();
end

% Spinach's own setup, which must run from inside the Spinach tree because
% fix_path.m calls addpath(genpath('etc')) and friends -- relative paths.
% Through spinach_fix_path.m, which is fix_path('noob') and, on a MATLAB older
% than upstream's R2026a floor, the release shim beside it, so that a site
% whose newest MATLAB is R2025b can run the reference without editing it.
% It prints the MATLAB_RELEASE and SPINACH_RELEASE_SHIM lines that the batch
% runner records in ledger field 13.
old_dir = pwd();
cd(spinach_dir);
spinach_fix_path();

% A one-off job's Spinach must resolve inside its own copy. existentials,
% create() and the caching functions all locate themselves, so a path that
% resolved anywhere else would write there.
if ~isempty(oneoff_root) && ~startsWith(which('existentials'), [oneoff_root filesep])
    error('run_example:wrongRoot', ...
          'Spinach resolved to %s, not to the job''s own copy under %s.', ...
          which('existentials'), oneoff_root);
end

% Proof that the path picked up the LIVE tree and not a stale one. kfigure
% exists only in Spinach-main-live, and most examples call it, so a
% wrong-tree load would otherwise surface as hundreds of identical
% undefined-function failures attributed to the examples rather than here.
if isempty(which('kfigure'))
    error('run_example:wrongTree', ...
          ['Spinach loaded from %s but kfigure is not on the path. That ' ...
           'function exists only in the live tree, so this is the frozen ' ...
           'snapshot or a broken checkout, not a fault in the example.'], ...
          spinach_dir);
end

% The capture shim, so an instrumented example can record its outputs. Named
% spinach_capture and not capture because MATLAB releases before R2026b ship a
% `capture`: Simulink 3D Animation's documentation gives it as a method of
% vrfigure, removed in R2026b.
addpath(this_dir);

% The pool timer (pool_timing_shim/'s headers say how it works), so that a
% run's time less its pool's opening can be read from the run itself. First on
% the path, and only now, so that Spinach's startup checks above ran without it
pool_timer_dir = fullfile(this_dir, 'pool_timing_shim');
addpath(pool_timer_dir, '-begin');
% Say so when another parpool or parcluster still comes first on the path
for timed = {'parpool', 'parcluster'}
    if ~startsWith(which(timed{1}), [pool_timer_dir filesep])
        fprintf(2, 'note: the pool timer''s %s is not the first on the path (%s); pools may go untimed\n', ...
                timed{1}, which(timed{1}));
    end
end

% Where this example's capture goes. Set BEFORE the example runs, because
% spinach_capture.m reads the variable at call time and no-ops when it is
% empty -- so an instrumented example run without a capture_dir behaves
% exactly as it always did.
%
% The name is derived here rather than passed in, by the same rule the Python
% driver uses: the roster path with '/' replaced by '__'. Two derivations of
% one rule is already one too many, but a caller-supplied filename would be a
% third place for the two sides to disagree about the name of one example,
% and a mismatch there reads as MISSING rather than as the wiring fault it is.
if nargin >= 3 && ~isempty(capture_dir)
    setenv('SPINTROPY_CAPTURE', capture_destination(example_path, capture_dir, proj_dir));
else
    setenv('SPINTROPY_CAPTURE', '');
end

if ~exist(plots_dir, 'dir')
    mkdir(plots_dir);
end

% The figures carry the example's capture key, as its parity capture does,
% and the figures an earlier run of the example left go before it runs
example_name = figure_key(example_path, proj_dir);
remove_older_figures(plots_dir, example_name);

% Anything the example leaves behind would otherwise be attributed to the
% next one, since figures accumulate across a session.
close('all');

failed = false;
err_report = '';
t0 = tic;

try
    run_isolated(example_path);
catch err
    failed = true;
    err_report = getReport(err, 'extended', 'hyperlinks', 'off');
end

compute_s = toc(t0);

% Save the figures whether or not the example failed: a partial figure is
% evidence about where it got to.
save_open_figures(plots_dir, example_name);
close('all');
cd(old_dir);

if failed
    fprintf(2, '%s\n', err_report);
end

% The verdict, on stdout just before COMPUTE_S, for run_capped.py's exit
% watchdog: a MATLAB that hangs at exit is killed a grace period after
% COMPUTE_S, and this line is then its exit status. Everything a run keeps,
% its captures and its figures, is written before it. Stdout, as COMPUTE_S
% is, because a log keeps the order of one stream only: the stderr report
% printed above can land after COMPUTE_S. The leading newline ends any line
% the example left open, which would otherwise run into this one.
fprintf(1, '\nEXAMPLE_EXIT %d\n', failed);

% Last line of stdout, fixed shape, so the batch runner can pick it out of
% whatever the example printed.
fprintf(1, 'COMPUTE_S %.3f\n', compute_s);

if failed
    exit(1);
else
    exit(0);
end

end


function run_isolated(example_path)
% Run the example in a workspace of its own.
%
% run() executes a script in the CALLING function's workspace, so calling it
% directly from run_example would let the example's variables land among the
% harness's own. An example that happened to assign `failed` or `t0` would
% then corrupt the measurement, silently and only for that one example. This
% wrapper holds nothing worth clobbering.

run(example_path);

end


function serialise_parfor()
% Stop parfor from opening a pool, the counterpart of SPINTROPY_SERIAL=1.
%
% Left to itself, every example that contains a parfor opens a pool sized to
% every core, and N batch workers doing that at once oversubscribe the machine
% N-fold. With AutoCreate off, parfor runs its body serially in the client,
% which is what the Python side does.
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


function save_open_figures(plots_dir, example_name)
% Save every open figure as a PNG, mirroring run_example.py's plt.show()
% patch. Spinach examples draw figures but write none of them as an image,
% and a figure still open when MATLAB exits is lost.
%
% exportgraphics draws the PNG through the figure's graphics renderer, and
% a renderer with no graphics hardware draws in software. A figure that it
% does not finish is written blank, garbled or with parts of it missing. So
% each PNG is read back, and one that is blank is drawn again from MATLAB's
% vector export (an SVG), which rsvg-convert turns into the PNG at the same
% resolution. Any other PNG is kept as the export wrote it, however long
% the export took: a garbled or partly drawn one is not told apart from a
% drawn one. The redraw is not tried for a figure with transparency, nor for
% one whose vector export may need more memory than the run has left, and
% then the blank PNG is kept. stderr names each figure redrawn, and each
% blank one kept, with the seconds its export took. A step that errors is
% noted on stderr and the next one runs, so that the run still reaches its
% verdict.

% The intermediate files, in a folder of this run's own that goes with it
scratch = export_scratch();
cleanup = onCleanup(@() remove_scratch(scratch));

figs = findall(0, 'Type', 'figure');

% Reverse so the numbering matches the order the example produced them, as
% the Python side does: the example in MATLAB's findall documentation lists
% three figures newest first.
figs = flipud(figs(:));

% What the renderer is still drawing on screen is waited out before any export is timed
if ~isempty(figs)
    try
        wait_for_renderer(scratch);
    catch wait_err
        fprintf(2, 'note: the wait for the renderer failed, so the first export may include it: %s\n', ...
                wait_err.message);
    end
end

for k = 1:numel(figs)
    name = sprintf('%s_fig%03d.png', example_name, k);
    target = fullfile(plots_dir, name);

    % The PNG export, timed on its own for the note of a blank one
    started = tic;
    try
        exportgraphics(figs(k), target, 'Resolution', 150);
    catch
        % MATLAB's exportgraphics documentation says it returns an error for
        % some figures that hold child containers, so saveas is tried next.
        % A figure that cannot be written is not a reason to fail the run,
        % but it must not pass silently either.
        try
            saveas(figs(k), target);
        catch fig_err
            fprintf(2, 'could not save figure %d of %s: %s\n', ...
                    k, example_name, fig_err.message);
        end
    end
    export_s = toc(started);

    % A PNG the renderer left blank is drawn again, and any other is kept
    if exist(target, 'file') == 2
        try
            blank = is_blank_render(target);
        catch read_err
            blank = false;
            fprintf(2, 'note: figure %d of %s could not be read back, so it is not known to be blank: %s\n', ...
                    k, example_name, read_err.message);
        end
        if blank
            redraw_from_vector(figs(k), target, scratch, export_s, k, example_name);
        end
    end
end

end


function folder = export_scratch()
% A new folder for the export's intermediate files. Inside a SLURM job, one
% whose SLURM_JOB_ID is set, it is made in the folder TMPDIR names, when
% that is an absolute path outside /tmp and /var/tmp: where the site points
% TMPDIR at the job's own scratch, a run ended before it removes the folder
% then leaves nothing in the repository. Otherwise it is made under this
% repository's tmp/: tempname() alone names a file in tempdir, which is
% /tmp/ whenever TMPDIR is unset. Empty, with a note on stderr, when it
% cannot be made.

% TMPDIR inside a job, and the repository's tmp/ outside one
job_tmp = getenv('TMPDIR');
usable_job_tmp = startsWith(job_tmp, '/') && ~startsWith([job_tmp '/'], {'/tmp/', '/var/tmp/'});
if ~isempty(getenv('SLURM_JOB_ID')) && usable_job_tmp
    root = job_tmp;
else
    root = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), 'tmp');
end

% A folder of this run's own under it
folder = tempname(root);
[made_root, root_message] = mkdir(root);
[made, message] = mkdir(folder);
if ~(made_root && made)
    fprintf(2, 'note: no folder for the figures'' intermediate files under %s (%s), so none is redrawn\n', ...
            root, strtrim([root_message ' ' message]));
    folder = '';
end

end


function remove_scratch(folder)
% Remove the folder export_scratch made, with whatever is still in it.

% A folder that could not be made, or is gone already, has nothing to remove
if ~isempty(folder) && isfolder(folder)
    [removed, message] = rmdir(folder, 's');
    if ~removed
        fprintf(2, 'note: could not remove %s: %s\n', folder, message);
    end
end

end


function wait_for_renderer(scratch)
% Export a hidden throwaway figure into the scratch folder, and close it.
% An export waits for what the renderer is still drawing, the example's
% figures on screen among it, and this one takes that wait, so that the
% first figure's export does not. Its PNG goes with the folder.

% No folder, no throwaway export
if isempty(scratch)
    return
end

% A hidden figure of one line, exported and closed
throwaway = figure('Visible', 'off');
plot(axes(throwaway), [0 1], [0 1]);
try
    exportgraphics(throwaway, fullfile(scratch, 'throwaway.png'), 'Resolution', 150);
catch throwaway_err
    fprintf(2, 'note: the renderer''s throwaway export failed: %s\n', throwaway_err.message);
end
close(throwaway);

end


function blank = is_blank_render(png_file)
% Whether a PNG shows no drawing: fewer than 16 colours. What the renderer
% writes for a figure it did not draw has two, black inside a white margin,
% and a drawn figure has hundreds, from its antialiased lines and text.

% The PNG as 8-bit colour, whether imread gives it indexed, 16-bit or plain
[image, map] = imread(png_file);
if ~isempty(map)
    image = uint8(255 * ind2rgb(image, map));
end
if isa(image, 'uint16')
    image = uint8(double(image) / 257);
end

% Its distinct colours, each pixel's channels read as one number
channels = min(3, size(image, 3));
pixels = double(reshape(image(:, :, 1:channels), [], channels));
blank = numel(unique(pixels * (256 .^ (0:channels - 1))')) < 16;

end


function redraw_from_vector(fig, target, scratch, export_s, k, example_name)
% Write a blank PNG of a figure again from the figure's vector export, an
% SVG of vector content, which rsvg-convert draws at 150 dpi. It is not
% tried for a figure with transparency, whose vector export can take
% minutes and more memory than the run has, nor when the memory the vector
% export may need (vector_export_need_mib) is more than the run has left
% (memory_left_mib): a run that reaches its memory limit is ended, and its
% verdict with it. An SVG that embeds a raster of the figure's size holds
% the renderer's drawing, not vectors, and is not used. Then, and when a
% step fails or the PNG it gives is blank as well, the blank PNG the export
% wrote is kept, and stderr says so. Either note gives the seconds the
% export took and the seconds the redraw took.

% Why the PNG is in doubt, for the note on stderr, and the redraw's clock
reason = sprintf('the export came back blank after %.1f s', export_s);
redraw_started = tic;

try
    % The two intermediate files, in the run's own folder
    vector_file = fullfile(scratch, sprintf('figure_%03d.svg', k));
    raster_file = fullfile(scratch, sprintf('figure_%03d.png', k));

    % What rules the vector export out before it starts
    if isempty(scratch)
        error('run_example:noScratch', 'there is no folder for its intermediate files');
    end
    if has_transparency(fig)
        error('run_example:transparent', 'the figure has transparency, which is not redrawn as vectors');
    end
    points = drawn_points(fig);
    need_mib = vector_export_need_mib(points);
    [left_mib, unread] = memory_left_mib();
    if isnan(left_mib)
        error('run_example:memoryUnread', 'the memory left to the run cannot be read (%s)', unread);
    end
    if need_mib > left_mib
        error('run_example:memory', ...
              'its vector export of %d points may need %.0f MiB, and the run has %.0f MiB left', ...
              points, need_mib, left_mib);
    end

    % The vector export, then the PNG drawn from it
    exportgraphics(fig, vector_file, 'ContentType', 'vector');
    if embeds_a_raster(vector_file, target)
        error('run_example:rasterInVector', 'the vector export embeds a raster of the figure in place of vectors');
    end
    command = sprintf('rsvg-convert --dpi-x 150 --dpi-y 150 --background-color white --format png --output %s %s', ...
                      shell_quoted(raster_file), shell_quoted(vector_file));
    [status, output] = system(command);
    if status ~= 0
        error('run_example:rsvgConvert', 'rsvg-convert exited %d: %s', status, strtrim(output));
    end

    % The redrawn PNG replaces the export's, unless it is blank too
    if is_blank_render(raster_file)
        error('run_example:blankVector', 'the PNG drawn from the vector export is blank as well');
    end
    movefile(raster_file, target, 'f');
    fprintf(2, 'note: figure %d of %s was drawn from its vector export, because %s; the redraw took %.1f s\n', ...
            k, example_name, reason, toc(redraw_started));
catch redraw_err
    fprintf(2, ['could not redraw figure %d of %s, so its PNG is the export as written, ' ...
                'although %s: %s (after %.1f s)\n'], ...
            k, example_name, reason, redraw_err.message, toc(redraw_started));
end

end


function count = drawn_points(fig)
% The points a figure's objects hold: for a contour the columns of its
% ContourMatrix, the lines it draws, and for any other object the largest of
% its XData, YData and ZData.

% Every object of the figure, each counted once
count = 0;
for drawn = findall(fig)'
    if isprop(drawn, 'ContourMatrix')
        count = count + size(get(drawn, 'ContourMatrix'), 2);
    else
        held = 0;
        for data_name = {'XData', 'YData', 'ZData'}
            if isprop(drawn, data_name{1})
                held = max(held, numel(get(drawn, data_name{1})));
            end
        end
        count = count + held;
    end
end

end


function need_mib = vector_export_need_mib(points)
% The memory, in MiB, that a vector export of this many points may take
% above what the run already uses: bytes_per_point for each point.

% A margin on two contour plots' measured exports, not a model of the export
bytes_per_point = 6144;
need_mib = points * bytes_per_point / 1048576;

end


function [left_mib, unread] = memory_left_mib()
% The memory, in MiB, that this process may still take: the least room left
% under the memory.max of each cgroup from its own (/proc/self/cgroup) up to
% the root, less each one's memory.current, and the system's MemAvailable
% (/proc/meminfo). NaN when either cannot be read, as off Linux, with the
% reason in unread.

% The process's own cgroup, and the system's available memory to start from
unread = '';
try
    cgroup_text = fileread('/proc/self/cgroup');
    relative = regexp(cgroup_text, '^0::(\S*)', 'tokens', 'once', 'lineanchors');
    folder = ['/sys/fs/cgroup' relative{1}];
    meminfo = fileread('/proc/meminfo');
    available = regexp(meminfo, '^MemAvailable:\s+(\d+) kB', 'tokens', 'once', 'lineanchors');
    left_mib = str2double(available{1}) / 1024;

    % Each cgroup with a limit, from this one up
    while numel(folder) > numel('/sys/fs/cgroup')
        if isfile(fullfile(folder, 'memory.max'))
            limit = strtrim(fileread(fullfile(folder, 'memory.max')));
            if ~strcmp(limit, 'max')
                used = str2double(strtrim(fileread(fullfile(folder, 'memory.current'))));
                left_mib = min(left_mib, (str2double(limit) - used) / 1048576);
            end
        end
        folder = fileparts(folder);
    end
catch read_err
    left_mib = NaN;
    unread = read_err.message;
end

end


function transparent = has_transparency(fig)
% Whether anything in the figure is drawn partly transparent: a face, edge
% or marker alpha other than 1, numeric or taken from data.

% Each alpha property, on every object of the figure that has it
transparent = false;
for alpha_name = {'FaceAlpha', 'EdgeAlpha', 'MarkerFaceAlpha', 'MarkerEdgeAlpha'}
    for drawn = findall(fig, '-property', alpha_name{1})'
        alpha = get(drawn, alpha_name{1});
        if ischar(alpha) || isstring(alpha) || any(alpha < 1)
            transparent = true;
            return
        end
    end
end

end


function embedded = embeds_a_raster(svg_file, png_file)
% Whether an SVG holds an image with at least a quarter of a PNG's pixels.
% MATLAB's SVG export, left to choose its content, writes what it does not
% draw as vectors as one image of the figure's size.

% The size of every image the SVG holds, against the PNG's
svg_text = fileread(svg_file);
sizes = regexp(svg_text, '<image\s[^>]*?width="([0-9.]+)"[^>]*?height="([0-9.]+)"', 'tokens');
png_info = imfinfo(png_file);
embedded = false;
for n = 1:numel(sizes)
    if str2double(sizes{n}{1}) * str2double(sizes{n}{2}) >= 0.25 * png_info.Width * png_info.Height
        embedded = true;
    end
end

end


function quoted = shell_quoted(text)
% A string as one single-quoted word for the POSIX shell that system() uses.

% Each quote inside closes the word, is escaped, and opens it again
quoted = ['''' strrep(text, '''', '''\''''') ''''];

end


function dest = capture_destination(example_path, capture_dir, proj_dir)
% The capture file for this example, keyed the way compare_corpus.py joins.
%
% The join key is the ROSTER path -- the .py path relative to
% src/spintropy/examples -- with '/' replaced by '__'. The MATLAB counterpart
% of an example sits at the same relative path under one of three roots, so
% the key is recovered by stripping whichever root this file is under:
%
%   $SPINTROPY_MATLAB_WORKDIR/examples/   the example's working root, which
%                                         the one-off job (scripts/submit/
%                                         slurm/oneoff.sbatch) stages for each
%                                         example alone and sets this variable
%                                         to (the copies over the pristine
%                                         layout, so relative data paths
%                                         resolve)
%   Validation/matlab-examples/           the instrumented copies, as tracked
%   Spinach-main-live/examples/           the pristine reference tree
%
% A path under none of them has no roster entry, hence no counterpart to
% compare against, so it is an error rather than a guessed name.

key = capture_key(example_path, proj_dir);

if isempty(key)
    error('run_example:captureRoot', ...
          ['capture_dir needs an example under $SPINTROPY_MATLAB_WORKDIR/examples ' ...
           '(which scripts/submit/slurm/oneoff.sbatch sets for each example), ' ...
           'Validation/matlab-examples or Spinach-main-live/examples, but got %s. ' ...
           'A file under none of them has no roster path to key the comparison on.'], ...
          example_path);
end

dest = fullfile(capture_dir, [key '.mat']);

end


function key = capture_key(example_path, proj_dir)
% The example's capture key: its path under the first of the three roots
% capture_destination names that holds it, with '/' replaced by '__' and no
% extension, or '' for a path under none of them.

roots = {fullfile(proj_dir, 'Validation', 'matlab-examples'), ...
         fullfile(proj_dir, 'Spinach-main-live', 'examples')};

% The working root comes first when the runner has set one
workdir = getenv('SPINTROPY_MATLAB_WORKDIR');
if ~isempty(workdir)
    roots = [{fullfile(workdir, 'examples')}, roots];
end

rel = '';
for k = 1:numel(roots)
    prefix = [roots{k} filesep];
    if strncmp(example_path, prefix, numel(prefix))
        rel = example_path(numel(prefix)+1:end);
        break
    end
end

if isempty(rel)
    key = '';
    return
end

[sub, base] = fileparts(rel);
key = strrep(fullfile(sub, base), filesep, '__');

end


function key = figure_key(example_path, proj_dir)
% The name an example's figures start with: its capture key, which its
% parity capture and run_example.py's figures carry too. A file under none
% of the roots has no key, and its figures carry its file name, which
% stderr notes.

key = capture_key(example_path, proj_dir);

if isempty(key)
    [~, key] = fileparts(example_path);
    fprintf(2, ['note: %s is under no examples root, so it has no capture key, ' ...
                'and its figures are named by its file name, %s\n'], example_path, key);
end

end


function remove_older_figures(plots_dir, example_name)
% Delete the figures an earlier run of this example left in plots_dir, the
% files <example_name>_fig<NNN>.png as save_open_figures names them, and
% nothing else: another example's figures and any other file stay.

older_figure = ['^' regexptranslate('escape', example_name) '_fig[0-9]+\.png$'];
for listed = dir(fullfile(plots_dir, [example_name '_fig*.png']))'
    if ~listed.isdir && ~isempty(regexp(listed.name, older_figure, 'once'))
        delete(fullfile(plots_dir, listed.name));
    end
end

end
