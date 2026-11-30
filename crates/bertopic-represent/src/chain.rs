//! A chain of representation models applied in order, as BERTopic applies a list of them:
//! each stage gets the words the stage before it returned.

use bertopic_core::{Representation, Result, TopicContext, TopicWords};

/// Representation models applied one after another.
#[derive(Default)]
pub struct Chain {
    stages: Vec<Box<dyn Representation>>,
}

impl Chain {
    /// A chain of `stages`, applied first to last.
    pub fn new(stages: Vec<Box<dyn Representation>>) -> Chain {
        Chain { stages }
    }

    /// Add a stage at the end of the chain.
    pub fn push(&mut self, stage: Box<dyn Representation>) {
        self.stages.push(stage);
    }

    /// The number of stages.
    pub fn len(&self) -> usize {
        self.stages.len()
    }

    /// Whether the chain has no stages.
    pub fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }
}

impl Representation for Chain {
    /// Each stage refines the words the previous one returned. An empty chain returns
    /// `current` unchanged.
    fn extract(&self, ctx: &TopicContext<'_>, current: &TopicWords) -> Result<TopicWords> {
        let mut topics = current.clone();
        for stage in &self.stages {
            topics = stage.extract(ctx, &topics)?;
        }
        Ok(topics)
    }
}
