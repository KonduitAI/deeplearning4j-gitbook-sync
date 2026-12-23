# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repo Is

This is the documentation site for Eclipse Deeplearning4j (DL4J) and its ecosystem (ND4J, DataVec, Arbiter, Keras import, SameDiff). It is a Jekyll-based static site hosted on GitHub Pages. The default branch is `master`; merges trigger automatic Jekyll builds that publish to deeplearning4j.org.

**Important:** The user guide docs under `docs/` are auto-generated from the main [deeplearning4j repo](https://github.com/eclipse/deeplearning4j/tree/master/docs). Do not edit them directly here -- changes will be overwritten.

## Local Development

Prerequisites: Ruby (suggest `rbenv`), NodeJS/NPM.

### Setup
```sh
gem install jekyll bundler
npm install
bundle install
```

### Running locally
Run these two commands in parallel (e.g., separate terminals):
```sh
bundle exec jekyll serve
gulp watch
```

`jekyll serve` builds the site and serves it with live reload. `gulp watch` compiles SCSS to CSS and concatenates JS on file changes.

### Regenerating tutorials
Tutorials are converted from Jupyter notebooks in the dl4j-examples repo:
```sh
cd utils
export DL4J_TUTORIALS_DIR=/path/to/dl4j-examples/tutorials/
bash convert_tutorials.sh
```

## Architecture

### Jekyll collections (defined in `_config.yml`)
- `docs/_latest/` -- current version docs, served at `/docs/latest/:name`
- `docs/_100-beta2/` -- versioned (1.0.0-beta4) docs, served at `/docs/1.0.0-beta4/:name`
- `docs/_tutorials/` -- tutorials converted from notebooks, served at `/tutorials/:name`

### Layouts (`_layouts/`)
- `default` -- standard pages (top-level markdown files)
- `guide` -- versioned user guide pages (applied automatically via `_config.yml` defaults)
- `tutorial` -- tutorial pages (applied automatically via `_config.yml` defaults)
- `api` -- API reference pages
- `index` -- landing page

### Frontmatter conventions
All pages require Jekyll frontmatter. Guide/tutorial pages use these fields:
```yaml
---
title: Full Page Title
short_title: Short Title        # displayed in navigation/cards
description: One-line summary   # used for tooltips and SEO
category: Category Name         # groups pages on the index (e.g., "Get Started", "Models")
weight: 1                       # sort order within category
---
```

Guide and tutorial layouts/versions are set by `_config.yml` defaults, so individual pages do not need `layout` or `version` fields.

### Asset pipeline
- `scss/` -> compiled by Gulp -> `css/`
- `js/` -> concatenated by Gulp -> `js/plugins/plugins.js`
- Gulp config is in `gulpfile.js`

### Chinese translations
`cn/` contains standalone Chinese-language pages. These use dedicated layouts/includes (`cn-default`, `cn-header`, etc.).

## Jekyll plugins
- `jekyll-sitemap` -- auto-generates sitemap.xml
- `jekyll-redirect-from` -- handles URL redirects (use `redirect_from:` in frontmatter)
