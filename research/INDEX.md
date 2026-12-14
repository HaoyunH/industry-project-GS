# Research procedure map

The research covers load/net load, classical and neural price forecasts,15-minute RT forecasts,next-day DA/RT trading,position sizing,ensembles andRL. These have different prediction cutoffs and evaluation cohorts.

- [Experiment procedures](../docs/EXPERIMENTS.md): source entrypoints and prerequisite datasets.
- [Model catalogue](../docs/MODEL_CATALOG.md): inputs,outputs,losses,assumptions and interpretation.
- [Data dictionary](../docs/DATA_DICTIONARY.md): units and publication clocks.
- [Backtest rules](../docs/BACKTEST_ASSUMPTIONS.md): validation,fills,costs and risk conventions.
- [Workflow configurations](../configs/workflows/): executable stages and local dependencies.

All raw/processed data,trained models,predictions,metrics,reports,presentations and source-capture manifests stay locally under ignored data/,output/,runs/,code/reports/ and presentations/. They are not included in this Git tree. Historical contents already committed on earlier branches remain in Git history; this change does not rewrite shared history.
