# Fontes do corpus

Arquivos baixados por `scripts/build_corpus.py` a partir da documentação oficial de
cada ferramenta, num commit fixo. Os textos pertencem aos seus autores e são
redistribuídos aqui sem modificações, sob as licenças abaixo. Os arquivos em si são
versionados com DVC (`data/corpus/raw/v1`, `data/corpus/raw/v2`).

| Repositório | Commit | Licença |
|---|---|---|
| [PrefectHQ/prefect](https://github.com/PrefectHQ/prefect) | `471c38470a1a` | Apache-2.0 |
| [argoproj/argo-rollouts](https://github.com/argoproj/argo-rollouts) | `62d3a0a7d1f9` | Apache-2.0 |
| [evidentlyai/evidently](https://github.com/evidentlyai/evidently) | `34771fe41c08` | Apache-2.0 |
| [feast-dev/feast](https://github.com/feast-dev/feast) | `136e3b102e8e` | Apache-2.0 |
| [great-expectations/great_expectations](https://github.com/great-expectations/great_expectations) | `e08d1a800c8b` | Apache-2.0 |
| [iterative/cml](https://github.com/iterative/cml) | `a3a66c74b218` | Apache-2.0 |
| [iterative/dvc.org](https://github.com/iterative/dvc.org) | `e1ba40dabde0` | Apache-2.0 |
| [kubernetes/website](https://github.com/kubernetes/website) | `b98428ed6d32` | CC-BY-4.0 |
| [mlflow/mlflow](https://github.com/mlflow/mlflow) | `132665360eed` | Apache-2.0 |
| [modelcontextprotocol/modelcontextprotocol](https://github.com/modelcontextprotocol/modelcontextprotocol) | `1f91d4918d3a` | CC-BY-4.0 (documentation; see repository LICENSE for MIT/Apache-2.0 parts) |
| [shap/shap](https://github.com/shap/shap) | `fc3e290e97ce` | MIT |
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | `ebbbff8d9c4c` | Apache-2.0 |

## Arquivos

| Arquivo local | Versões | Tópico | Origem |
|---|---|---|---|
| `kubernetes/overview.md` | v1, v2 | kubernetes | [kubernetes/website/content/en/docs/concepts/overview/_index.md](https://github.com/kubernetes/website/blob/b98428ed6d32869ca780eecdb3ac6e60bbb73ea1/content/en/docs/concepts/overview/_index.md) |
| `kubernetes/overview.pt.md` | v1, v2 | kubernetes | [kubernetes/website/content/pt-br/docs/concepts/overview/_index.md](https://github.com/kubernetes/website/blob/b98428ed6d32869ca780eecdb3ac6e60bbb73ea1/content/pt-br/docs/concepts/overview/_index.md) |
| `kubernetes/components.pt.md` | v1, v2 | kubernetes | [kubernetes/website/content/pt-br/docs/concepts/overview/components.md](https://github.com/kubernetes/website/blob/b98428ed6d32869ca780eecdb3ac6e60bbb73ea1/content/pt-br/docs/concepts/overview/components.md) |
| `mcp/architecture.mdx` | v1 | mcp | [modelcontextprotocol/modelcontextprotocol/docs/docs/2025-06-18/learn/architecture.mdx](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/1f91d4918d3ac1bcba1ecfa06832c2ef1429994c/docs/docs/2025-06-18/learn/architecture.mdx) |
| `mcp/architecture.mdx` | v2 | mcp | [modelcontextprotocol/modelcontextprotocol/docs/docs/2026-07-28/learn/architecture.mdx](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/1f91d4918d3ac1bcba1ecfa06832c2ef1429994c/docs/docs/2026-07-28/learn/architecture.mdx) |
| `great-expectations/gx-overview.md` | v1, v2 | data-validation | [great-expectations/great_expectations/docs/docusaurus/docs/core/introduction/gx_overview.md](https://github.com/great-expectations/great_expectations/blob/e08d1a800c8b759c84b820e420f5699392c53a98/docs/docusaurus/docs/core/introduction/gx_overview.md) |
| `great-expectations/create-an-expectation.md` | v1, v2 | data-validation | [great-expectations/great_expectations/docs/docusaurus/docs/core/define_expectations/create_an_expectation.md](https://github.com/great-expectations/great_expectations/blob/e08d1a800c8b759c84b820e420f5699392c53a98/docs/docusaurus/docs/core/define_expectations/create_an_expectation.md) |
| `great-expectations/test-an-expectation.md` | v1, v2 | data-validation | [great-expectations/great_expectations/docs/docusaurus/docs/core/define_expectations/test_an_expectation.md](https://github.com/great-expectations/great_expectations/blob/e08d1a800c8b759c84b820e420f5699392c53a98/docs/docusaurus/docs/core/define_expectations/test_an_expectation.md) |
| `mlflow/tracking.mdx` | v1, v2 | experiment-tracking | [mlflow/mlflow/docs/docs/classic-ml/tracking/index.mdx](https://github.com/mlflow/mlflow/blob/132665360eedf8e065917659fc5266f215c90378/docs/docs/classic-ml/tracking/index.mdx) |
| `mlflow/tracking-quickstart.mdx` | v1, v2 | experiment-tracking | [mlflow/mlflow/docs/docs/classic-ml/tracking/quickstart/index.mdx](https://github.com/mlflow/mlflow/blob/132665360eedf8e065917659fc5266f215c90378/docs/docs/classic-ml/tracking/quickstart/index.mdx) |
| `mlflow/model-registry.mdx` | v1, v2 | model-registry | [mlflow/mlflow/docs/docs/classic-ml/model-registry/index.mdx](https://github.com/mlflow/mlflow/blob/132665360eedf8e065917659fc5266f215c90378/docs/docs/classic-ml/model-registry/index.mdx) |
| `mlflow/model-registry-tutorial.mdx` | v1, v2 | model-registry | [mlflow/mlflow/docs/docs/classic-ml/model-registry/tutorial.mdx](https://github.com/mlflow/mlflow/blob/132665360eedf8e065917659fc5266f215c90378/docs/docs/classic-ml/model-registry/tutorial.mdx) |
| `dvc/get-started.md` | v1, v2 | dvc | [iterative/dvc.org/content/docs/start/index.md](https://github.com/iterative/dvc.org/blob/e1ba40dabde0ca6e9a8b192b304ff97a586ae4bf/content/docs/start/index.md) |
| `dvc/remote-storage.md` | v1, v2 | dvc | [iterative/dvc.org/content/docs/user-guide/data-management/remote-storage/index.md](https://github.com/iterative/dvc.org/blob/e1ba40dabde0ca6e9a8b192b304ff97a586ae4bf/content/docs/user-guide/data-management/remote-storage/index.md) |
| `prefect/get-started.mdx` | v1, v2 | pipelines | [PrefectHQ/prefect/docs/v3/get-started/index.mdx](https://github.com/PrefectHQ/prefect/blob/471c38470a1a1a45683dff25c17e2929774908b3/docs/v3/get-started/index.mdx) |
| `prefect/flows.mdx` | v1, v2 | pipelines | [PrefectHQ/prefect/docs/v3/concepts/flows.mdx](https://github.com/PrefectHQ/prefect/blob/471c38470a1a1a45683dff25c17e2929774908b3/docs/v3/concepts/flows.mdx) |
| `prefect/tasks.mdx` | v2 | pipelines | [PrefectHQ/prefect/docs/v3/concepts/tasks.mdx](https://github.com/PrefectHQ/prefect/blob/471c38470a1a1a45683dff25c17e2929774908b3/docs/v3/concepts/tasks.mdx) |
| `cml/readme.md` | v1, v2 | cicd | [iterative/cml/README.md](https://github.com/iterative/cml/blob/a3a66c74b218b08710f42bf599b066e37cb4cba7/README.md) |
| `argo-rollouts/canary.md` | v1, v2 | deploy-strategies | [argoproj/argo-rollouts/docs/features/canary/index.md](https://github.com/argoproj/argo-rollouts/blob/62d3a0a7d1f9cdfe86b7644b7da5a571254e94f4/docs/features/canary/index.md) |
| `argo-rollouts/bluegreen.md` | v1, v2 | deploy-strategies | [argoproj/argo-rollouts/docs/features/bluegreen.md](https://github.com/argoproj/argo-rollouts/blob/62d3a0a7d1f9cdfe86b7644b7da5a571254e94f4/docs/features/bluegreen.md) |
| `evidently/readme.md` | v1, v2 | monitoring | [evidentlyai/evidently/README.md](https://github.com/evidentlyai/evidently/blob/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/README.md) |
| `evidently/grafana-data-drift.md` | v1, v2 | monitoring | [evidentlyai/evidently/examples/grafana/grafana_data_drift_dashboard/README.md](https://github.com/evidentlyai/evidently/blob/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/examples/grafana/grafana_data_drift_dashboard/README.md) |
| `evidently/service.md` | v1, v2 | monitoring | [evidentlyai/evidently/examples/service/README.md](https://github.com/evidentlyai/evidently/blob/34771fe41c08ca074d96a52aaf4a45cd640cbaf5/examples/service/README.md) |
| `shap/readme.md` | v1, v2 | explainability | [shap/shap/README.md](https://github.com/shap/shap/blob/fc3e290e97ce12f76d1175d24c6e3023b4ca7d69/README.md) |
| `vllm/index.md` | v2 | serving | [vllm-project/vllm/docs/README.md](https://github.com/vllm-project/vllm/blob/ebbbff8d9c4caea0edd653c99e65e1344148ea5c/docs/README.md) |
| `vllm/quickstart.md` | v2 | serving | [vllm-project/vllm/docs/getting_started/quickstart.md](https://github.com/vllm-project/vllm/blob/ebbbff8d9c4caea0edd653c99e65e1344148ea5c/docs/getting_started/quickstart.md) |
| `vllm/automatic-prefix-caching.md` | v2 | serving | [vllm-project/vllm/docs/features/automatic_prefix_caching.md](https://github.com/vllm-project/vllm/blob/ebbbff8d9c4caea0edd653c99e65e1344148ea5c/docs/features/automatic_prefix_caching.md) |
| `feast/introduction.md` | v2 | feature-store | [feast-dev/feast/docs/README.md](https://github.com/feast-dev/feast/blob/136e3b102e8e714fb12d39b3b230b2063efbbd7c/docs/README.md) |
| `feast/concepts-overview.md` | v2 | feature-store | [feast-dev/feast/docs/getting-started/concepts/overview.md](https://github.com/feast-dev/feast/blob/136e3b102e8e714fb12d39b3b230b2063efbbd7c/docs/getting-started/concepts/overview.md) |
| `feast/architecture-overview.md` | v2 | feature-store | [feast-dev/feast/docs/getting-started/architecture/overview.md](https://github.com/feast-dev/feast/blob/136e3b102e8e714fb12d39b3b230b2063efbbd7c/docs/getting-started/architecture/overview.md) |
| `feast/feature-view.md` | v2 | feature-store | [feast-dev/feast/docs/getting-started/concepts/feature-view.md](https://github.com/feast-dev/feast/blob/136e3b102e8e714fb12d39b3b230b2063efbbd7c/docs/getting-started/concepts/feature-view.md) |
