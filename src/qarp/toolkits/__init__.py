"""Domain toolkits.  Public depth: one namespace per toolkit, none imported here.

A toolkit is the classical side of one application domain: it states a problem
in that domain's terms, turns it into objects core takes (operators, matrices,
vectors, core blocks) and reads results back.  Core never imports a toolkit,
and toolkits never import each other (conventions §15).
"""

__all__: list[str] = []
