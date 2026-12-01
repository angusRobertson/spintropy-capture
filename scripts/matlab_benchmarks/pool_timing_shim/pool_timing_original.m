function original = pool_timing_original(name)
% A handle to MATLAB's own function of a name. Syntax:
%
%               original=pool_timing_original(name)
%
% Parameters:
%
%     name       - the function's name, such as 'parpool'
%
% Outputs:
%
%     original   - a handle to the first function of that name on the
%                  path outside this directory
%
% The files of this directory shadow MATLAB functions of their own names
% (parpool.m, parcluster.m). Each reaches the function it shadows through
% this: the first function of that name on the path outside this directory,
% taken as a handle from its own directory, as r2025b_shim/xmlread.m reaches
% MATLAB's xmlread. An error, by name, when there is none.

% Every function of the name on the path, less this directory's
own_dir = fileparts(mfilename('fullpath'));
candidates = which(name, '-all');
shadowed = candidates(~startsWith(candidates, [own_dir filesep]));
if isempty(shadowed)
    error('pool_timing_shim:noOriginal', ...
          'No %s on the path but the pool timer''s own, in %s.', name, own_dir);
end

% MATLAB's own function, reached from its own directory
here = cd(fileparts(shadowed{1}));
original = str2func(name);
cd(here);
end
