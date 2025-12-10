Sys.setenv(R_FUTURE_GLOBALS_MAXSIZE = "Inf")
options(future.globals.maxSize = +Inf)

library(rpart)
library(tidymodels)
library(dplyr)
library(tidyr)
library(embed)
library(bonsai)
library(lightgbm)
library(rpart)
library(themis)
library(doParallel)
library(foreach)
library(doFuture)
library(future)
library(finetune)

Sys.setenv(OMP_NUM_THREADS = "1", MKL_NUM_THREADS = "1",
           OPENBLAS_NUM_THREADS = "1", NUMEXPR_NUM_THREADS = "1")

Sys.setenv(R_FUTURE_GLOBALS_MAXSIZE = "Inf")

plan(multisession, workers = max(1, parallel::detectCores() - 1))
registerDoFuture()
options(
  future.scheduling = 2,
  future.globals.maxSize = +Inf
)

train = readr::read_csv("train.csv")
test = readr::read_csv("test.csv")
ss = readr::read_csv(("sample_submission.csv"))

boost_model <- boost_tree(tree_depth=tune(),
                          trees=tune(),
                          learn_rate=tune()) %>%
  set_engine("lightgbm") %>% #or "xgboost" but lightgbm is faster6
  set_mode("regression")

rec_boost <- recipe(loss~., data=head(train)) %>%
  update_role(id, new_role="id") %>%
  step_mutate_at(all_nominal_predictors(), fn = as.factor) %>%
  step_lencode_mixed(all_nominal_predictors(), outcome = "loss") %>% 
  step_range(all_numeric_predictors(), min=0, max=1)

boost_wf <- workflow() %>%
  add_recipe(rec_boost) %>%
  add_model(boost_model)

mygrid <- grid_regular(
  trees(),
  tree_depth(),
  learn_rate(),
  levels = 5
)

CV_results <- tune_race_anova(
  boost_wf,
  resamples = vfold_cv(train, v = 5, strata = loss),
  grid = mygrid,
  metrics = metric_set(rmse),
  control = control_race(parallel_over = "resamples", verbose_elim = TRUE, verbose = TRUE)
)

bestTune <- CV_results %>%
  select_best()

## Finalize the Workflow & fit it5
final_wf <-
  boost_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data=train)

## Predict
amazon_predictions = final_wf %>%
  predict(new_data = test)

submission_out <- tibble(
  id = test$id,
  loss = amazon_predictions$.pred
)

# write a new file (recommended)
readr::write_csv(submission_out, "my_submission_claims.csv")

plan(sequential)
registerDoSEQ()

