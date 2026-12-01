function varargout = parpool(varargin)
% MATLAB's own parpool, timed, for the corpus harness. Syntax:
%
%                        pool=parpool(...)
%
% Parameters:
%
%     varargin   - the arguments of MATLAB's own parpool, passed on
%                  unchanged
%
% Outputs:
%
%     varargout  - what MATLAB's parpool returned
%
% run_example.m puts this directory first on the path once Spinach's startup
% checks have run, on every host and release. A call of parpool whose
% arguments are no objects, such as the parpool(n) of
% examples/benchmarks/parallelization_1.m, then comes here. This file calls
% MATLAB's own parpool with the arguments it was given, returns what that
% returned, and prints one line on stdout for the pool it opened:
%
%     SPINTROPY_POOL_OPEN_S=<seconds, three decimals>
%
% The seconds are the wall time of MATLAB's parpool call alone, from just
% before it to just after it returned. The pool, its size and its options are
% the caller's: nothing is added, removed or reordered. A parpool that raises
% an error prints no line, and the error reaches the caller as MATLAB raised
% it. The clock is a tic handle of this file's own.
%
% NOT EVERY POOL COMES HERE. Spinach's create.m opens its pool as
% parpool(c,n,...) on a cluster object c, and MATLAB sends a call whose
% argument is an object to that object's own parpool method, never to a
% function on the path. parcluster.m and pool_timing_cluster.m, beside this
% file, time that call. Whether a pool that MATLAB opens by itself, at a
% parfor with no pool running, comes through either is not measured.

% MATLAB's own function
original = pool_timing_original('parpool');

% At least one output is asked for, as a call with none still sets ans
opening = tic;
[varargout{1:max(nargout, 1)}] = original(varargin{:});
fprintf(1, 'SPINTROPY_POOL_OPEN_S=%.3f\n', toc(opening));
end
