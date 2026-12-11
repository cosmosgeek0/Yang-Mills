# Yang–Mills

**Finite Wilson transfer operators.** The paper derives the one-plaquette SU(2) enclosure and gives an explicit finite-cube example where the proposed positive Fourier-coefficient cone fails to be invariant. It states the couplings and the limits on extrapolation. [Read the PDF](yang-mills-finite-transfer.pdf) · [LaTeX](yang-mills-finite-transfer.tex).

**Uniform conditional Haar mixing in Wilson lattice gauge theory.** For finite four-dimensional Wilson lattices, the paper estimates how closely a path holonomy approaches Haar measure after conditioning on the other links. The constants are uniform in lattice volume and exterior configurations. The number of available plaquette-independent links and the coupling enter the bound explicitly. Establishing a positive physical mass gap requires additional continuum and infrared estimates.

[Manuscript](Yang_Mills_conditional_mixing.pdf) · [Editable LaTeX](Yang_Mills_conditional_mixing.tex)

**Wilson-link source and positive-character estimates.** The companion gives a finite-volume error bound for approximating the Wilson measure and an explicit example in which aligned link laws converge while rescaled plaquette sources retain a discrepancy. Its statements concern the finite-cutoff measure. [PDF](yang-mills-wilson-source-companion.pdf) · [LaTeX](yang-mills-wilson-source-companion.tex) · [Finite checks](check_wilson_source.py).

## Finite transfer-operator checks

[Run the four finite-model checks](finite_transfer_checks.py) with Python 3 on macOS, using the system Accelerate library for the floating-point eigenvalue starting estimates. Rational checks certify the reported enclosures. The exact one-plaquette SU(2) calculation includes the infinite character tail. At coupling 64 it bounds the eigenvalue ratio between 0.0298407827 and 0.0298407829. A separate twelve-edge cube gives an upper bound of −314604817/10¹² for the specified Fourier-coefficient matrix element at temporal coupling 4 and spatial coupling 10⁻⁵. The two-face sign cycle and SO(3) normalizer are comparison tests. The script runs the original research routines. These model-specific bounds do not establish a continuum mass gap.
