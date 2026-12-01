function doc = xmlread(filename, varargin)
% Answers parsexml.m's xmlread(file,'XMLEngine','maxp') as R2026a does, on a
% MATLAB older than R2026a. Syntax:
%
%                  doc=xmlread(filename,varargin)
%
% Parameters:
%
%     filename   - the XML file to read
%
%     varargin   - xmlread's options, passed on unchanged
%
% Outputs:
%
%     doc        - the document: from matlab.io.xml.dom.Parser for the
%                  call parsexml.m makes, from MATLAB's own xmlread for
%                  every other call
%
% R2025b takes that call and returns a Java DOM, whose nodes have no
% Children property, so Spinach's parsexml.m parses nothing. MATLAB's
% documented matlab.io.xml.dom.Parser returns the DOM that parsexml.m reads.
% Every other caller gets MATLAB's own xmlread, found by name, as this file
% shadows it. spinach_fix_path.m puts this directory on the path only where
% Spinach refuses the release.

% The one call this file answers differently
callers = dbstack(1);
if ~isempty(callers) && strcmp(callers(1).name, 'parsexml') && numel(varargin) == 2 ...
        && strcmpi(varargin{1}, 'XMLEngine') && strcmpi(varargin{2}, 'maxp')
    parser = matlab.io.xml.dom.Parser;
    doc = parser.parseFile(filename);
    return
end

% MATLAB's own function, reached from its own directory
shadowed = which('xmlread', '-all');
here = cd(fileparts(shadowed{2}));
original = str2func('xmlread');
cd(here);
doc = original(filename, varargin{:});
end
