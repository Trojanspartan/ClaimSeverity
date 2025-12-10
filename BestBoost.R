Sys.setenv(R_FUTURE_GLOBALS_MAXSIZE = "Inf")
options(future.globals.maxSize = +Inf)

library(rpart)
library(tidymodels)
library(dplyr)
library(tidyr)
library(embed)
library(bonsai)
library(lightgbm)
library(themis)
library(doFuture)
library(future)
library(finetune)
library(vroom)
library(readr)
library(progressr)
library(lightgbm)

set.seed(123)

Sys.setenv(
  OMP_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  NUMEXPR_NUM_THREADS = "1"
)

Sys.setenv(R_FUTURE_GLOBALS_MAXSIZE = "Inf")

plan(multisession, workers = 4)
registerDoFuture()
options(
  future.scheduling      = 2,
  future.globals.maxSize = +Inf
)

#------------------------
# Data
#------------------------
train <- readr::read_csv("train.csv")
test  <- readr::read_csv("test.csv")
ss    <- readr::read_csv("sample_submission.csv")

#------------------------
# Model spec
#------------------------
boost_model <- boost_tree(
  tree_depth = tune(),
  trees      = tune(),
  learn_rate = tune()
) %>%
  set_engine("lightgbm") %>%
  set_mode("regression")

claims_rec <- recipe(loss ~ ., data = train) %>%
  update_role(id, new_role = "ID") %>%
  step_other(all_nominal_predictors(), threshold = 0.01, other = "other") %>%
  step_lencode(all_nominal_predictors(), outcome = vars(loss)) %>%
  step_log(loss, offset = 1, skip = TRUE) %>%
  step_zv(all_predictors())
# step_normalize(all_predictors())

boost_wf <- workflow() %>%
  add_recipe(claims_rec) %>%
  add_model(boost_model)

mygrid <- tune_grid(
  trees(),
  tree_depth(),
  learn_rate(),
  levels = 5 
)

folds <- vfold_cv(train, v = 5, strata = loss)

#handlers(global = TRUE)
#handlers("txtprogressbar")

#with_progress({
  CV_results <- tune_race_anova(
    boost_wf,
    resamples = folds,
    grid      = mygrid,
    metrics   = metric_set(rmse),
    control   = control_race(parallel_over = "resamples", verbose_elim = TRUE, verbose = FALSE)
  )
#})

bestTune <- CV_results %>%
  select_best()

final_wf <- boost_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data = train)

test_preds <- predict(final_wf, new_data = test) %>%
  mutate(loss = exp(.pred) - 1)  # back to original scale

submission_out <- tibble(
  id   = test$id,
  loss = test_preds$loss
)

write_csv(submission_out, "my_submission_claims.csv")

plan(sequential)
