@TITLE@
@RULE@

WHAT THIS FOLDER CONTAINS
  @TEX@      the poster text and layout  (edit this file)
  style/bigdata-poster.sty  shared style: colours, fonts, title banner, block and table formats (edit here to restyle)
  style/bigdata-project.sty project identity: team names, institution, project topic, research question (edit here to change them)
  inc\llm_validation_poster.tex  text of the block "LLM image screening: validation" (generated from the pilot results)
  figures\             the images used by the poster (do not rename or move)
@FIGLIST@
                       poster_bc_map.pdf   (map of British Columbia in the title banner)
  build_poster.bat     double-click to build the PDF on Windows
  README.txt           this file

The poster is A1 portrait (594 x 841 mm), one page, made with the LaTeX class "tikzposter".


1. ONE-TIME SETUP (Windows)
  The poster is built with Tectonic, a small self-contained LaTeX program. Nothing else is needed:
  the fonts (TeX Gyre Heros, a Helvetica-like font) and the tikzposter class are downloaded by Tectonic itself.
  a) Download the Windows release of Tectonic from its releases page
       https://github.com/tectonic-typesetting/tectonic/releases
     (choose the Windows .zip), unzip it, and copy tectonic.exe into THIS folder
     (or into any folder that is on your PATH).
  b) The first build needs an internet connection: Tectonic downloads the LaTeX packages and fonts
     it needs and keeps them in a cache. Later builds work offline.


2. BUILD THE PDF
  Easiest:  double-click  build_poster.bat

  Or in Command Prompt / PowerShell, inside this folder:
       tectonic -X compile @TEX@

  Result:  @PDF@   (in the same folder)
  Close the PDF in your viewer before building again, otherwise Windows may refuse to overwrite it.


3. HOW TO EDIT THE TEXT
  Open @TEX@ in any text editor (Notepad, VS Code, ...). Save as UTF-8.

  Title banner (near the top of the file)
       \setpostertitle{...}      the poster title
       \setposterauthors{...}    author line (set to \teamdevelopers, the developers' names)
       \setposterinstitute{...}  institution, place and supervisor (set from \teamgroup and \teamsupervisor)
       \setsubtitle{...}         the line under the title
  The team, the institution (Canada High School Big Data Challenge, Calgary, Alberta), the project topic and the
  research question are defined once in style/bigdata-project.sty. To change a name, the institution or the
  question, edit that file (\teamdevelopers, \teamsupervisor, \teamgroup, \projectrqworkshort); every block
  that uses them follows. The block "Project context" is  \pblock{Project context}{\projectcontextposter}.

  Layout: three columns, 28% | 44% | 28% of the page width. Blocks, top to bottom:
@STRUCTURE@

  Each box is a block:
       \pblock{Block title}{
         Text of the block.
       }
  A block can contain bullet lists, formulas, tables and figures. Blocks are drawn from top to bottom inside
  the column they are written in; move a whole \pblock{...}{...} to another column to move the box.
  Block colours: blocks are crimson by default. The line  \supplementaryblocks  switches the following blocks
  to navy, and  \primaryblocks  switches back to crimson. (Used in the hindcast poster only.)

  Formatting you can use inside a block
       \textbf{bold}    \emph{italic}
       \begin{itemize} \item first point \item second point \end{itemize}      bullet list
       $x_{s,t}$                                                               maths
       {\color{HSBDCCrimson}\textbf{crimson text}}   {\color{HSBDCNavy}navy text}
       \begin{tikzfigure}[Caption text.]  \plotfig{full}{figures/name.png}  \end{tikzfigure}
         figure size: \plotfig{full|compact|small}{file}  =  100% | 80% | 68% of the block width, centred

  Characters that need a backslash:
       %  ->  \%       &  ->  \&       #  ->  \#       $  ->  \$       _  ->  \_
  Typing rules used in this poster
       thousands separator:   2{,}280          (not 2,280)
       dash for ranges:       1984--2024        (two hyphens)
       minus sign:            $-0.0075$
       opening / closing quotes:   ``like this''


4. KEEP EVERYTHING ON THE PAGE
  A tikzposter is always exactly one page, so a column that is too long does NOT create a second page:
  it simply runs off the bottom edge and the last block is cut off. After every edit open the PDF and check:
    - the last block of each of the three columns is completely visible, with a margin below it;
    - no text is cut off.
  If a column is too long: shorten the text, delete a bullet, or move a block to a shorter column.
  Text size is the first option of the \documentclass line (17pt). Use 14pt for smaller text (more room) or 20pt for larger text,
  but at 20pt the blocks of this poster no longer fit on the page without cutting content.
  Figures can be made smaller with \plotfig{compact}{...} or \plotfig{small}{...}.
  The gap between blocks is  blockverticalspace=6mm  in the same line.


5. IMAGES
  The figures in the figures\ folder are ready-made files. If you only edit text, leave them alone.
  To swap an image, keep the same file name and replace the file.
  Numbers in the poster text are copied from the full report; if you change a number, check it against the report.


6. IF THE BUILD FAILS
  - Read the first line starting with "error:" - it gives the file and line number.
  - "Missing $ inserted" / "Misplaced alignment tab": an unescaped  _  %  &  or  #  in the text (see section 3).
  - "Runaway argument" / "File ended while scanning": a missing closing brace }  in a \pblock{...}{...}.
  - "tectonic is not recognised": tectonic.exe is not in this folder or on PATH (section 1a).
  - "Cannot download" on the first run: check the internet connection.

The outline of British Columbia is from Natural Earth (public domain); the dots are the 2,280 salmon census sites.
