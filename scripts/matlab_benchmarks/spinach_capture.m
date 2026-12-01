function spinach_capture(varargin)

% Records the scientific outputs of an example for Spintropy parity
% comparison. Syntax:
%
%     spinach_capture('fid',fid,'spectrum',spectrum);
%
% Parameters:
%
%     varargin  - name-value pairs: each name a valid variable name, each
%                 value numeric or logical
%
% Outputs:
%
%     none; the outputs captured so far in this session are written to
%     the file that SPINTROPY_CAPTURE names
%
% The call is a NO-OP unless the environment variable SPINTROPY_CAPTURE
% names a destination file, so an instrumented example costs nothing in
% ordinary use and behaves exactly as it did before instrumentation.
%
% Each example declares what it produces, by name, rather than having a
% harness guess. The names must match those in the corresponding Spintropy
% capture() call, so the two captures line up key for key.
%
% Values may be real or complex, dense or sparse, scalar or array. Sparse
% input is densified on write: these are outputs being archived for
% comparison, not operands, and a dense array is what both sides can be
% read back as.
%
% Repeated calls accumulate. A later call re-using a key overwrites it, so
% an example that captures inside a loop records the final iteration.
%
% A single call is all-or-nothing. Every value is checked before any of them
% reaches the buffer, so a call that refuses one output buffers none of them,
% and a call that declares nothing leaves no trace at all. A call that
% contributed nothing therefore writes no file, rather than a file a consumer
% would read as a real capture whose outputs had all gone missing.
%
% One key is not the caller's: spintropy_provenance, a char row vector
% recording which generation of which source file produced the capture. Its
% shape is
%
%     schema=1
%     source_path=<repo-relative path of the executing source>
%     source_sha256=<hex digest of that file, or unavailable:<reason>>
%     captured_utc=<ISO-8601 instant>
%
% and the Spintropy side writes the same block under the same key. The path
% is a diagnostic and the HASH is the check, because an example is executed
% from a working root staged for it alone ($SPINTROPY_MATLAB_WORKDIR) rather
% than from the tracked copy it was made from. The Python counterpart, named
% at the end of this header, writes the same block.
%
% It is written on the first call that contributes an output, and on no other,
% so a later call cannot overwrite it and a call archiving nothing cannot mint
% a record of itself.
%
% That name is REFUSED when an example declares it, exactly as the Spintropy
% side refuses it. Accepting it would replace the record with the caller's
% own value and report nothing at all about having done so, and the two
% writers must turn the same name away for the same reason.
%
% Assembling the block never raises. Whatever fails on the way is written as
% unavailable:<reason> into the field it could not fill, so the four lines
% are always there to be parsed, and a capture hook never takes down an
% example that has already done the work. The reasons come from the same small
% vocabulary the Spintropy writer uses, because one block from two writers is
% one format to parse only if both writers spell it the same way.
%
% Written with -v7.3 (HDF5), because the default MAT format cannot hold a
% variable over 2 GB and several of the Fokker-Planck examples exceed that.
%
% Python counterpart: src/spintropy/kernel/utilities/spinach_capture.py
%
% angus.robertson@chem.lu.se

% The buffer survives between calls within one MATLAB session
persistent buffer;
if isempty(buffer), buffer=struct(); end

% Do nothing unless capture is switched on
destination=getenv('SPINTROPY_CAPTURE');
if isempty(destination), return; end

% Who called us, taken here and not later. dbstack reports the frames that
% are live at the point of the call. Note also that run() has already cd'd
% into the example's own folder, so pwd says nothing about where the example
% is and the absolute path in the stack is the only honest answer.
first_call=~isfield(buffer,'spintropy_provenance');
if first_call, stack=dbstack('-completenames'); end

% Name-value pairs, so an odd count is a caller error
if mod(numel(varargin),2)~=0
    error('spinach_capture: arguments must be name-value pairs.');
end

% Absorb this call into a LOCAL struct, never straight into the buffer. A call
% that raises part-way must leave nothing behind, and assigning into the
% persistent buffer as the loop went would keep whichever outputs preceded the
% bad one, so the next call would archive them as though the failed call had
% succeeded. The Spintropy side buffers into a local dict for the same reason.
call=struct();
for n=1:2:numel(varargin)

    name=varargin{n}; value=varargin{n+1};

    % Names become struct fields, so they must be valid identifiers
    if ~ischar(name)&&~isstring(name)
        error('spinach_capture: output names must be character strings.');
    end
    name=char(name);
    if ~isvarname(name)
        error(['spinach_capture: ' name ' is not a valid variable name.']);
    end

    % A valid identifier, and still not the caller's to give. This field holds
    % the record of which source produced the capture, and an assignment here
    % would overwrite it with a number on the second and every later call,
    % raising nothing and logging nothing, so the loss would be invisible.
    if strcmp(name,'spintropy_provenance')
        error(['spinach_capture: spintropy_provenance is reserved for the '...
               'record of which source file produced this capture. Declare '...
               'the output under another name.']);
    end

    % Densify sparse, and refuse anything not numeric
    if issparse(value), value=full(value); end
    if ~isnumeric(value)&&~islogical(value)
        error(['spinach_capture: ' name ' is not numeric, so it cannot be '...
               'compared against Spintropy. Capture its numeric parts '...
               'by name instead of the container.']);
    end

    call.(name)=value;

end

% A call declaring nothing has nothing to archive. Returning here rather than
% falling through is what keeps a zero-argument call from leaving a file that
% holds the provenance block and no science: the pair count would pass, the
% loop above would not run, and the audit downstream reads only the recorded
% hash, so it would certify that file as describing its source.
names=fieldnames(call);
if isempty(names), return; end

% The whole call got through, so the buffer may have it
for n=1:numel(names), buffer.(names{n})=call.(names{n}); end

% Where this capture came from, assembled outside the loop above rather than
% inside it: that loop demands a numeric or logical value and this field is a
% char row vector, so it must not be put through the same gate. It goes in
% after the merge because it records a capture that exists, and the call above
% is the first one that made it exist. The line needs no guard of its own
% because provenance_block does not raise, which is a contract that function
% keeps rather than a hope this line is relying on.
if first_call, buffer.spintropy_provenance=provenance_block(stack); end

% Make sure the destination directory exists
directory=fileparts(destination);
if ~isempty(directory)&&~exist(directory,'dir'), mkdir(directory); end

% MATLAB has no atexit, so the file is rewritten on every call. That is
% acceptable because an example calls capture() once or twice, whereas the
% Python side buffers to atexit because .npz is a zip archive and rewriting
% it per call would be quadratic.
save(destination,'-struct','buffer','-v7.3');

end


function block=provenance_block(stack)

% Assembles the spintropy_provenance text block from an already-taken stack.
% st(1) is spinach_capture itself, so st(2) is the example that called it,
% and a stack shorter than that means we were called from the command line
% or from an eval, where there is no source file to name. Both fields say so
% in that case, in the words the Spintropy side uses, and neither says
% 'unknown': no consumer may be able to read either one as a real answer.
%
% Nothing here throws. Each step that can fail stands in a try of its own, so
% a clock that will not answer still leaves the hash in place and a path that
% cannot be made relative still leaves the timestamp, and the block comes out
% with its four fields either way. A capture hook that killed an eight-hour
% example because it could not stat a file would be a far worse outcome than
% a capture that cannot say which generation it came from.

try
    if numel(stack)<2
        source_path=unavailable('no-caller-frame'); source_sha256=source_path;
    else
        source_path=repo_relative(stack(2).file);
        source_sha256=sha256_of(stack(2).file);
    end
catch err
    source_path=unavailable(reason_token(err,'source-failed'));
    source_sha256=source_path;
end

try
    stamp=char(datetime('now','TimeZone','UTC','Format','yyyy-MM-dd''T''HH:mm:ss''Z'''));
catch err
    stamp=unavailable(reason_token(err,'clock-failed'));
end

block=sprintf(['schema=1\n' ...
               'source_path=%s\n' ...
               'source_sha256=%s\n' ...
               'captured_utc=%s\n'],source_path,source_sha256,stamp);

end


function relative=repo_relative(source_file)

% The path recorded in the block, made repo-relative with forward slashes so
% that a capture taken on one checkout is still recognisable on another. The
% repository root is the nearest ancestor directory holding pyproject.toml;
% a source that lies outside the repository keeps its absolute path, which
% is a fact worth seeing rather than an error.

relative=strrep(source_file,'\','/');
directory=fileparts(source_file);
while ~isempty(directory)
    if exist(fullfile(directory,'pyproject.toml'),'file')
        root=strrep(directory,'\','/');
        prefix=[root '/']; if endsWith(root,'/'), prefix=root; end
        if startsWith(relative,prefix), relative=relative(numel(prefix)+1:end); end
        return;
    end
    parent=fileparts(directory);
    if strcmp(parent,directory), break; end
    directory=parent;
end

end


function digest=sha256_of(source_file)

% SHA-256 of the source file's bytes, through the JVM, which is present
% under -batch because this project never passes -nojvm. Hashing is
% best-effort: whatever went wrong is recorded in the field and the capture
% goes on, because a capture lost to a failed digest would be a far worse
% outcome than a capture that cannot say which generation it came from.
%
% The two ways of failing are told apart because the Spintropy side tells them
% apart and one consumer reads both blocks: a source that is not there at all
% is no-source-file, and a source that is there and will not open or read is
% unreadable-<what failed>. isfile is the test rather than exist: MATLAB's
% exist documentation says exist searches the search path, which can lead to
% unexpected results, and that isfile searches only the specified path or the
% current folder.

if ~isfile(source_file), digest=unavailable('no-source-file'); return; end

fid=fopen(source_file,'r');
if fid<0, digest=unavailable('unreadable-fopen'); return; end

try
    bytes=fread(fid,Inf,'*uint8'); fclose(fid); fid=-1;
    engine=java.security.MessageDigest.getInstance('SHA-256');
    engine.update(bytes);
    digest=lower(reshape(dec2hex(typecast(engine.digest(),'uint8'),2)',1,[]));
catch err
    if fid>=0, fclose(fid); end
    digest=unavailable(['unreadable-' reason_token(err,'read-failed')]);
end

end


function text=unavailable(reason)

% The marker written into a field whose value could not be obtained. The
% reason is ONE token, drawn from the small vocabulary the Spintropy writer
% uses -- no-caller-frame, no-source-file, unreadable-<what failed> -- because
% the same block is written by two hands and read by one, and a consumer that
% must learn a second set of words for the same conditions is parsing two
% formats rather than one.

text=['unavailable:' reason];

end


function token=reason_token(err,fallback)

% A short, stable, COLON-FREE word for what went wrong, for the conditions the
% shared vocabulary above does not name. An MException identifier is the stable
% part of an error and would be the obvious choice whole, but it carries colons
% of its own and a reason holding a colon is no longer one token:
% unavailable:spinach_capture:sourceUnreadable reads as a marker with two of
% them. Only the last component is kept, which is the part that says what
% happened. MATLAB leaves the identifier empty for some errors, so the caller
% says what should stand in its place.

token=err.identifier;
if ~isempty(token), token=regexp(token,'[^:]+$','match','once'); end
if isempty(token), token=fallback; end

end

% Everything should be made as simple as possible, but no simpler.
%
% Albert Einstein
