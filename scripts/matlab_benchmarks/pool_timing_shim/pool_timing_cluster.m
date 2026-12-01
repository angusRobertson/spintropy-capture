classdef pool_timing_cluster < handle
% A cluster object of MATLAB's, with its parpool timed. Syntax:
%
%            c=pool_timing_cluster(parcluster('Processes'))
%
% Parameters:
%
%     cluster    - MATLAB's own cluster object
%
% Outputs:
%
%     c          - an object that stands in for that cluster object
%
% Stands in for the cluster object in Spinach's create.m (parcluster.m,
% beside this file, puts it there). It holds MATLAB's own cluster
% object and is nothing else:
%
%   * c.Name reads the property of MATLAB's object, and c.Name = value,
%     nested forms such as c.AdditionalProperties.(name) = value included,
%     sets it there, on the object the pool is then opened on;
%   * parpool(c, ...) calls MATLAB's own parpool on MATLAB's object with the
%     same arguments, returns the pool it returned, and prints
%
%         SPINTROPY_POOL_OPEN_S=<seconds, three decimals>
%
%     the wall time of that call alone, on a tic handle of its own.
%
% The pool, its size and its options are therefore create.m's. A function
% called as f(c) other than parpool is not forwarded and fails by name:
% create.m calls none (Spinach 2.13).

    properties (Access = private)
        % MATLAB's own cluster object
        cluster
    end

    methods

        function obj = pool_timing_cluster(cluster)
            obj.cluster = cluster;
        end

        function varargout = parpool(obj, varargin)
            % MATLAB's own parpool on MATLAB's own object, timed
            opening = tic;
            [varargout{1:max(nargout, 1)}] = parpool(obj.cluster, varargin{:});
            fprintf(1, 'SPINTROPY_POOL_OPEN_S=%.3f\n', toc(opening));
        end

        function varargout = subsref(obj, subscripts)
            % Every read is a read of MATLAB's object
            [varargout{1:nargout}] = subsref(obj.cluster, subscripts);
        end

        function obj = subsasgn(obj, subscripts, value)
            % Every assignment is made on MATLAB's object
            obj.cluster = subsasgn(obj.cluster, subscripts, value);
        end

    end

end
