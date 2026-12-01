function varargout = parcluster(varargin)
% MATLAB's own parcluster, whose answer to Spinach's create.m is wrapped
% so that the pool create.m opens on it is timed, and a run's time less its
% pool's opening can be read from the run itself. Syntax:
%
%                         c=parcluster(...)
%
% Parameters:
%
%     varargin   - the arguments of MATLAB's own parcluster, passed
%                  on unchanged
%
% Outputs:
%
%     varargout  - what MATLAB's parcluster returned; for the one call
%                  create.m makes, its cluster object is wrapped in a
%                  pool_timing_cluster
%
% create.m opens its pool as parpool(c,n,...) on the cluster object c that
% parcluster gave it. MATLAB sends that call to the object's own parpool
% method, so no parpool on the path sees it (parpool.m, beside this file,
% says so). This file therefore answers the one parcluster call create.m
% makes with a pool_timing_cluster around MATLAB's own cluster object: every
% property create.m reads or sets is read or set on MATLAB's object, and its
% parpool call is MATLAB's own, on that object, with create.m's arguments,
% timed. Every other caller gets what MATLAB's parcluster returned,
% untouched, as r2025b_shim/xmlread.m answers one caller and hands the rest
% to MATLAB.

% MATLAB's own function, with the caller's arguments
original = pool_timing_original('parcluster');
[varargout{1:max(nargout, 1)}] = original(varargin{:});

% The cluster of create.m alone is wrapped
callers = dbstack(1);
if ~isempty(callers) && strcmp(callers(1).name, 'create')
    varargout{1} = pool_timing_cluster(varargout{1});
end
end
