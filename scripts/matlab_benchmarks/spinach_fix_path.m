function shim_active = spinach_fix_path()
% Upstream's fix_path('noob'), also on a MATLAB it refuses. Syntax:
%
%          cd(spinach_dir); shim_active = spinach_fix_path();
%
% Outputs:
%
%     shim_active - true when the release shim answered upstream's
%                   release check, false when fix_path('noob') passed
%                   as upstream wrote it
%
% Call it from inside the Spinach tree, as fix_path itself must be: it adds
% Spinach's directories by relative paths. On R2026a and later it does
% exactly what fix_path('noob') does and nothing more.
%
% On an older MATLAB, upstream's existentials.m refuses with
%
%     Spinach requires Matlab R2026a or later.
%
% after fix_path has already reset the path and added the Spinach tree. That
% refusal -- matched by its exact message, and no other error -- is caught,
% the folder r2025b_shim/ beside this file is put first on the path, and
% existentials() runs again. Every other check it makes still runs and still
% fails as upstream wrote it. The shim stays on the path for the session,
% because create() calls existentials() again for every example.
%
% This lets a site whose newest MATLAB is R2025b, such as COSMOS, run the
% corpus: every row is tagged with the release, and Spinach-main-live/, the
% reference, is never edited. A refusal with a different floor -- R2026b, say
% -- does not match and is rethrown, because whether to run below a new floor
% is a new question that this shim does not answer.
%
% Prints the two lines the batch runner reads into ledger field 13:
%
%     MATLAB_RELEASE R2025b
%     SPINACH_RELEASE_SHIM 1

shim_active = false;
try
    fix_path('noob');
catch err
    if ~strcmp(err.message, 'Spinach requires Matlab R2026a or later.')
        rethrow(err);
    end
    shim_dir = fullfile(fileparts(mfilename('fullpath')), 'r2025b_shim');
    addpath(shim_dir, '-begin');
    existentials();
    shim_active = true;
    fprintf(1, ['Spinach refused MATLAB %s (R2026a or later required); its release check ' ...
                'is answered by %s, and every other startup check passed.\n'], ...
            matlabRelease.Release, shim_dir);
end

fprintf(1, 'MATLAB_RELEASE %s\n', matlabRelease.Release);
fprintf(1, 'SPINACH_RELEASE_SHIM %d\n', shim_active);

end
