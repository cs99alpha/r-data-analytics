# Installs the CRAN packages used by the projects (same list as DESCRIPTION).
pkgs <- c("boot", "car", "caret", "e1071", "fastDummies", "forecast", "greybox",
          "klaR", "knitr", "pROC", "rmarkdown", "TSA", "tseries", "zoo")
install.packages(setdiff(pkgs, rownames(installed.packages())))
