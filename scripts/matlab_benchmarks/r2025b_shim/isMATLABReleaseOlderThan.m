function isOlder = isMATLABReleaseOlderThan(release, stage, update)
% A shadow of MATLAB's own function, put on the path by
% scripts/matlab_benchmarks/spinach_fix_path.m and by nothing else. Syntax:
%
%          isOlder=isMATLABReleaseOlderThan(release,stage,update)
%
% Parameters:
%
%     release    - the release asked about, such as 'R2026a'
%
%     stage      - "prerelease" (the default) or "release"
%
%     update     - the update number, 0 by default
%
% Outputs:
%
%     isOlder    - true when the running MATLAB is older than the
%                  release asked about, as MATLAB's isMATLABReleaseOlderThan
%                  documentation states the question, except in the one
%                  case below
%
% It is there only when upstream Spinach has refused the running MATLAB:
% Spinach-main-live/kernel/integrity/existentials.m asks
%
%     if isMATLABReleaseOlderThan('R2026a')
%         error('Spinach requires Matlab R2026a or later.');
%     end
%
% and a site whose newest MATLAB is R2025b, as COSMOS's is, runs the harness
% on R2025b anyway, with every ledger row tagged R2025b+shim, and
% Spinach-main-live -- the reference -- is never edited to do it.
%
% It answers the documented question differently in ONE case: when the
% caller is existentials and the question is R2026a, it says false. Every
% other caller and every other question gets a comparison worked out again
% here, because the original cannot be called by name while this file
% shadows it: true when the running release is older than the release asked
% about, as MATLAB's isMATLABReleaseOlderThan documentation states it.
% Measured from the workspace on R2025b, R2026a gives 1, R2025b 0, R2020a 0
% and R2027a 1.
%
% What the shim cannot do is supply anything R2026a has and R2025b lacks. An
% example that needs it fails as though it were broken, which is the risk
% accepted in running R2025b; the release in field 13 of every row is how
% such a failure is told apart from a fault in the port.

arguments
    release {mustBeTextScalar}
    stage {mustBeTextScalar} = "prerelease"
    update (1,1) {mustBeInteger, mustBeNonnegative} = 0
end

% The one question this file exists to answer differently
callers = dbstack(1);
if ~isempty(callers) && strcmp(callers(1).name, 'existentials') && strcmpi(release, 'R2026a')
    isOlder = false;
    return
end

% Otherwise compare the release asked about with the running one
stage = validatestring(stage, ["prerelease", "release"]);
asked = lower(string(release));
current = matlabRelease;
running = lower(string(current.Release));
if asked == running
    if string(stage) == string(current.Stage)
        isOlder = update > current.Update;
    else
        isOlder = string(stage) > string(current.Stage);
    end
else
    isOlder = asked > running;
end

end
