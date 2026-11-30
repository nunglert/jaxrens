Tutorials
=========

Runnable end-to-end walk-throughs, driven the way ``jaxrens`` is
actually used: a YAML config and a few terminal commands.  Each
tutorial's config is a real file under ``examples/tutorials/`` and is
included here verbatim, so the page and the file cannot drift apart.

Quickstart
----------

Small, fast, and self-contained — each finishes in seconds to a few tens
of seconds on a CPU and needs nothing but the repo.  Start here.

.. toctree::
   :maxdepth: 1

   00_gaussian_2d
   01_rens_toy
   02_lj_cluster

Advanced
--------

Real interatomic potentials, periodic cells with pressure,
multi-replica exchange across a pressure ladder, and adsorbates on a fixed
slab. These examples already require 
a good chunk of simulation time, hence here we only discuss some practical 
aspects of the input files.

.. toctree::
   :maxdepth: 1

   03_lj_npt
   04_mace_run
   05_lj_surface
