# SPDX-License-Identifier: GPL-2.0-or-later
# Copyright (C) 2026 Yusuf Eminoğlu (Geophilo)
"""LaTeX of every method formula (the same strings as the model card and manual of 02SpatialML).

Render them with KaTeX or MathJax.
Each entry: key -> (title, LaTeX, reference keys).
"""

from __future__ import annotations

FORMULAS = {
    "variogram": (
        "Matheron semivariogram",
        r"\hat{\gamma}(h) = \frac{1}{2N(h)} \sum_{\lVert s_i - s_j \rVert \in h} \left(z_i - z_j\right)^2",
        ["Matheron 1963", "Cressie 1985"],
    ),
    "cressie": (
        "Cressie weighted least squares",
        r"\min_{\theta} \sum_k N(h_k)\left(\frac{\hat{\gamma}(h_k)}{\gamma(h_k;\theta)} - 1\right)^2",
        ["Cressie 1985"],
    ),
    "wasserstein": (
        "Wasserstein distance between distance distributions",
        r"W = \int_0^{\infty} \left|\hat{G}_{ij}(d) - \hat{G}^{*}_{j}(d)\right|\,\mathrm{d}d",
        ["Milà et al. 2022", "Linnenbrink et al. 2024"],
    ),
    "ols": (
        "Ordinary least squares",
        r"\hat{\beta} = (X^\top X)^{-1} X^\top y,\qquad \hat{y}_0 \pm t_{1-\alpha/2,\,n-k}\, s\sqrt{1 + x_0^\top (X^\top X)^{-1} x_0}",
        ["Fotheringham, Brunsdon & Charlton 2002"],
    ),
    "rf": ("Random forest", r"\hat{f}(x) = \frac{1}{T}\sum_{t=1}^{T} f_t(x)", ["Breiman 2001"]),
    "qrf": (
        "Quantile regression forest weights",
        r"w_i(x) = \frac{1}{T}\sum_{t=1}^{T} \frac{c_{ti}\,\mathbf{1}[i \in L_t(x)]}{\sum_{j} c_{tj}\,\mathbf{1}[j \in L_t(x)]},\qquad \hat{F}(y \mid x) = \sum_i w_i(x)\,\mathbf{1}[y_i \le y]",
        ["Meinshausen 2006"],
    ),
    "gbm": (
        "Gradient boosting with Newton leaves",
        r"F_m(x) = F_{m-1}(x) + \nu\,\gamma_{l(x)},\qquad \gamma_l = \frac{\sum_{i \in l} g_i}{\sum_{i \in l} h_i + \lambda}",
        ["Friedman 2001", "Friedman 2002"],
    ),
    "conformal": (
        "Split-conformal interval",
        r"\hat{y} \pm q,\qquad q = |r|_{(\lceil (n+1)(1-\alpha) \rceil)}",
        ["Lei et al. 2018"],
    ),
    "gwr": (
        "Geographically weighted regression",
        r"\hat{\beta}(u_i) = (X^\top W_i X)^{-1} X^\top W_i y,\qquad w_{ij} = \left(1 - (d_{ij}/d_{k})^2\right)^2 \mathbf{1}[d_{ij} < d_{k}]",
        ["Brunsdon, Fotheringham & Charlton 1996"],
    ),
    "aicc": (
        "Corrected AIC for GWR",
        r"\mathrm{AIC_c} = 2n\ln\hat{\sigma} + n\ln 2\pi + n\,\frac{n + \operatorname{tr}S}{n - 2 - \operatorname{tr}S}",
        ["Hurvich, Simonoff & Tsai 1998"],
    ),
    "mgwr": (
        "Multiscale GWR",
        r"y_i = \sum_{j=0}^{k} \beta_{b_j j}(u_i)\, x_{ij} + \varepsilon_i",
        ["Fotheringham, Yang & Kang 2017", "Oshan et al. 2019"],
    ),
    "moran": (
        "Moran's I of residuals",
        r"I = \frac{n}{S_0}\,\frac{\sum_i \sum_j w_{ij} z_i z_j}{\sum_i z_i^2}",
        ["Moran 1950"],
    ),
    "ccc": (
        "Lin's concordance correlation",
        r"\rho_c = \frac{2 s_{xy}}{s_x^2 + s_y^2 + (\bar{x} - \bar{y})^2}",
        ["Lin 1989"],
    ),
    "r2": (
        "Coefficient of determination",
        r"R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}",
        [],
    ),
    "gap": (
        "Optimism gap",
        r"\Delta = \mathrm{RMSE}_{\text{spatial CV}} - \mathrm{RMSE}_{\text{random CV}}",
        ["Ploton et al. 2020"],
    ),
    "perm": (
        "Permutation importance",
        r"I_j = \frac{1}{R}\sum_{r=1}^{R} \left[L\big(y, f(X^{(j,r)})\big) - L\big(y, f(X)\big)\right]",
        ["Breiman 2001", "Fisher, Rudin & Dominici 2019"],
    ),
    "shap": (
        "SHAP local accuracy",
        r"f(x) = \phi_0 + \sum_{j=1}^{p} \phi_j(x)",
        ["Lundberg et al. 2020"],
    ),
    "linshap": (
        "Linear SHAP",
        r"\phi_j(x) = \beta_j(u)\,(x_j - \bar{x}_j)",
        ["Lundberg & Lee 2017"],
    ),
    "pdp": (
        "Partial dependence",
        r"\bar{f}_j(z) = \frac{1}{n}\sum_{i=1}^{n} f(z, x_{i,-j})",
        ["Friedman 2001"],
    ),
    "ale": (
        "Accumulated local effects",
        r"\hat{f}_j(z) = \sum_{k=1}^{k(z)} \frac{1}{n_k}\sum_{i:\,x_{ij} \in (z_{k-1}, z_k]} \left[f(z_k, x_{i,-j}) - f(z_{k-1}, x_{i,-j})\right] - c",
        ["Apley & Zhu 2020"],
    ),
    "di": (
        "Dissimilarity index",
        r"\mathrm{DI}(x) = \frac{\min_i d(x, x_i)}{\bar{d}},\qquad \text{AOA} = \{x : \mathrm{DI}(x) \le Q_3 + 1.5\,\mathrm{IQR}\}",
        ["Meyer & Pebesma 2021"],
    ),
}

REFERENCES = {
    "Apley & Zhu 2020": "Apley, D. W., & Zhu, J. (2020). Visualizing the effects of predictor variables in black box supervised learning models. Journal of the Royal Statistical Society B, 82(4), 1059-1086.",
    "Breiman 2001": "Breiman, L. (2001). Random forests. Machine Learning, 45, 5-32.",
    "Brenning 2012": "Brenning, A. (2012). Spatial cross-validation and bootstrap for the assessment of prediction rules in remote sensing: the R package sperrorest. IGARSS 2012, 5372-5375.",
    "Brunsdon, Fotheringham & Charlton 1996": "Brunsdon, C., Fotheringham, A. S., & Charlton, M. E. (1996). Geographically weighted regression: a method for exploring spatial nonstationarity. Geographical Analysis, 28(4), 281-298.",
    "Cressie 1985": "Cressie, N. (1985). Fitting variogram models by weighted least squares. Mathematical Geology, 17(5), 563-586.",
    "da Silva & Fotheringham 2016": "da Silva, A. R., & Fotheringham, A. S. (2016). The multiple testing issue in geographically weighted regression. Geographical Analysis, 48(3), 233-247.",
    "Fisher, Rudin & Dominici 2019": "Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful. Journal of Machine Learning Research, 20(177), 1-81.",
    "Fotheringham, Brunsdon & Charlton 2002": "Fotheringham, A. S., Brunsdon, C., & Charlton, M. (2002). Geographically Weighted Regression. Wiley.",
    "Fotheringham, Yang & Kang 2017": "Fotheringham, A. S., Yang, W., & Kang, W. (2017). Multiscale geographically weighted regression (MGWR). Annals of the American Association of Geographers, 107(6), 1247-1265.",
    "Friedman 2001": "Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics, 29(5), 1189-1232.",
    "Friedman 2002": "Friedman, J. H. (2002). Stochastic gradient boosting. Computational Statistics & Data Analysis, 38(4), 367-378.",
    "Goldstein et al. 2015": "Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2015). Peeking inside the black box: visualizing statistical learning with plots of individual conditional expectation. Journal of Computational and Graphical Statistics, 24(1), 44-65.",
    "Hurvich, Simonoff & Tsai 1998": "Hurvich, C. M., Simonoff, J. S., & Tsai, C.-L. (1998). Smoothing parameter selection in nonparametric regression using an improved Akaike information criterion. Journal of the Royal Statistical Society B, 60(2), 271-293.",
    "Ke et al. 2017": "Ke, G., et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 30.",
    "Le Rest et al. 2014": "Le Rest, K., Pinaud, D., Monestiez, P., Chadoeuf, J., & Bretagnolle, V. (2014). Spatial leave-one-out cross-validation for variable selection in the presence of spatial autocorrelation. Global Ecology and Biogeography, 23(7), 811-820.",
    "Lei et al. 2018": "Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., & Wasserman, L. (2018). Distribution-free predictive inference for regression. Journal of the American Statistical Association, 113(523), 1094-1111.",
    "Lin 1989": "Lin, L. I.-K. (1989). A concordance correlation coefficient to evaluate reproducibility. Biometrics, 45(1), 255-268.",
    "Linnenbrink et al. 2024": "Linnenbrink, J., Milà, C., Ludwig, M., & Meyer, H. (2024). kNNDM CV: k-fold nearest-neighbour distance matching cross-validation for map accuracy estimation. Geoscientific Model Development, 17, 5897-5912.",
    "Lundberg & Lee 2017": "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems 30.",
    "Lundberg et al. 2020": "Lundberg, S. M., Erion, G., Chen, H., et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2, 56-67.",
    "Matheron 1963": "Matheron, G. (1963). Principles of geostatistics. Economic Geology, 58(8), 1246-1266.",
    "Meinshausen 2006": "Meinshausen, N. (2006). Quantile regression forests. Journal of Machine Learning Research, 7, 983-999.",
    "Meyer & Pebesma 2021": "Meyer, H., & Pebesma, E. (2021). Predicting into unknown space? Estimating the area of applicability of spatial prediction models. Methods in Ecology and Evolution, 12(9), 1620-1633.",
    "Meyer & Pebesma 2022": "Meyer, H., & Pebesma, E. (2022). Machine learning-based global maps of ecological variables and the challenge of assessing them. Nature Communications, 13, 2208.",
    "Milà et al. 2022": "Milà, C., Mateu, J., Pebesma, E., & Meyer, H. (2022). Nearest neighbour distance matching leave-one-out cross-validation for map validation. Methods in Ecology and Evolution, 13(6), 1304-1316.",
    "Mitchell et al. 2019": "Mitchell, M., Wu, S., Zaldivar, A., et al. (2019). Model cards for model reporting. Proceedings of FAT* 2019, 220-229.",
    "Moran 1950": "Moran, P. A. P. (1950). Notes on continuous stochastic phenomena. Biometrika, 37(1/2), 17-23.",
    "Oshan et al. 2019": "Oshan, T. M., Li, Z., Kang, W., Wolf, L. J., & Fotheringham, A. S. (2019). mgwr: a Python implementation of multiscale geographically weighted regression. ISPRS International Journal of Geo-Information, 8(6), 269.",
    "Ploton et al. 2020": "Ploton, P., Mortier, F., Réjou-Méchain, M., et al. (2020). Spatial validation reveals poor predictive performance of large-scale ecological mapping models. Nature Communications, 11, 4540.",
    "Pohjankukka et al. 2017": "Pohjankukka, J., Pahikkala, T., Nevalainen, P., & Heikkonen, J. (2017). Estimating the prediction performance of spatial models via spatial k-fold cross validation. International Journal of Geographical Information Science, 31(10), 2001-2019.",
    "Roberts et al. 2017": "Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography, 40(8), 913-929.",
    "Valavi et al. 2019": "Valavi, R., Elith, J., Lahoz-Monfort, J. J., & Guillera-Arroita, G. (2019). blockCV: an R package for generating spatially or environmentally separated folds for k-fold cross-validation of species distribution models. Methods in Ecology and Evolution, 10(2), 225-232.",
    "Wadoux et al. 2021": "Wadoux, A. M. J.-C., Heuvelink, G. B. M., de Bruin, S., & Brus, D. J. (2021). Spatial cross-validation is not the right way to evaluate map accuracy. Ecological Modelling, 457, 109692.",
    "Yu et al. 2020": "Yu, H., Fotheringham, A. S., Li, Z., Oshan, T., Kang, W., & Wolf, L. J. (2020). Inference in multiscale geographically weighted regression. Geographical Analysis, 52(1), 87-106.",
}
