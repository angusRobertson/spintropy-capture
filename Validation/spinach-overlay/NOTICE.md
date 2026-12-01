# These files are MATLAB Spinach's

Every other file under this directory is a file of MATLAB Spinach,
<https://github.com/IlyaKuprov/Spinach>, at the path it has in Spinach's own
tree. None of them is this harness's code. Spinach is distributed under the MIT
licence, whose copyright and permission notice is reproduced below as Spinach's
`LICENSE.md` gives it.

Each file is upstream's at commit b4d1b550 (2026-09-27), as changed or added by
six of upstream's later fixes of its own bugs and by one commit of the capture's
own, which adapts two of upstream's test files to that tree. Together they are
the MATLAB reference the published tables were captured with.
`Validation/corpus/reference_fixes.tsv` lists each file with its git blob id and
says which commit brought it, and `scripts/sync_reference.py` copies the files
over a clone of upstream at that commit and checks the tree that results.

## Spinach's licence

Copyright (c) 2005-2025 ILYA KUPROV

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
