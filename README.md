# [Personal Website](https://xijiz.github.io)

Open `index.html` directly to preview the site. Links such as `#zh/books` and
`#en/events` preserve both the language and the section.

## Updating papers

Run `python3 tools/import_scholar.py` from the repository root to merge new
titles from [Google Scholar](https://scholar.google.com/citations?user=680xDzoAAAAJ&hl=en).
If Scholar is unavailable, pass the path to an exported CSV file instead.
Review the new entries in `static/js/papers.js` and add any available PDF
links and figures. The importer preserves existing links and figure captions.

## Image sources

- Organization marks come from [Kuaishou](https://www.kuaishou.com/official/material-lib),
  [Zhejiang University](https://www.zju.edu.cn/xxbs/list.htm) and
  [Northeast Electric Power University](https://www.neepu.edu.cn/).
- The [book cover](https://e.dangdang.com/touch/products/1901407847.html) matches ISBN 978-7-111-82435-0.
- The AICon logo comes from [the conference slides, page 32](https://file.jgvogel.cn/125/upload/resources/file/598373.pdf#page=32).
- Paper illustrations come from [BLM-Guard, Fig. 2](https://arxiv.org/pdf/2602.18193#page=3),
  [AdDriftBench, Fig. 1](https://aclanthology.org/2025.findings-emnlp.545.pdf#page=1),
  [Gazetteers in Chinese NER, Fig. 3](https://arxiv.org/pdf/2207.02802#page=9),
  [XCode, Fig. 4](https://doi.org/10.1145/3506696),
  [Stylized image captioning, Fig. 2](http://cjc.ict.ac.cn/online/onlinepaper/lzh-20221215211217.pdf#page=5),
  [KACE, Fig. 3](https://aclanthology.org/2021.acl-long.196.pdf#page=4) and
  [Counterfactual Generator, Fig. 1](paper/cfgen.pdf).
