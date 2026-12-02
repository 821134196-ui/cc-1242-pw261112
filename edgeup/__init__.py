"""edgeup — offline upgrade-bundle planner for edge sites.

Generates feasible upgrade/rollback sequences for a site that goes
offline carrying both the old and the new version of every component,
honouring cross-component compatibility windows and the site's limit on
simultaneously unpacked copies.  No network access is ever used or
assumed: a version without a payload inside the bundle does not exist
as far as the planner is concerned.
"""

__version__ = "0.1.0"
