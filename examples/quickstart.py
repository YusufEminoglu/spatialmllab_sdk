"""Run a whole study on the demo landscape and print the leaderboard and the AOA share."""

import spatialmllab as sml

demo = sml.demo_landscape()
table = demo.table
res = sml.run_study(
    table,
    cv="knndm",
    pred_xy=demo.prediction_xy(),
    models=("ols", "rf", "gbm", "gwr"),
    model_params={"rf": {"n_trees": 100}, "gbm": {"n_estimators": 200}},
    tune=False,
    importance_repeats=5,
)
print(res.foldsets["knndm"].note)
for s in res.leaderboard:
    print(
        f"{s.model:5s} {s.scheme:7s} RMSE {s.rmse:.3f}  coverage {s.coverage}  Moran's I {s.moran_i_residual:.3f}"
    )
print("best:", res.best, " optimism gap:", {k: round(v, 3) for k, v in res.optimism_gap().items()})
imp = res.importance[res.best]
print("importance:", {nm: round(float(v), 3) for nm, v in zip(imp.names, imp.mean)})
for line in res.log:
    print("log:", line)
maps = res.predict_grid(demo.stack(), demo.x_min, demo.y_max, demo.cell)
print("AOA share of the grid:", round(sml.aoa_share(maps["aoa"]), 3))
