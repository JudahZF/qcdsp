//! Memory plan of a network (IR 3) on the device.
//!
//! The network runs once per 32-sample call, operation by operation over the whole call. A
//! buffer with history is a ring: this call's rows start at its cursor, and the rows before
//! them are the past, read with circular addressing. The plan has one of two orders ([`Order`]):
//!
//! ```text
//! time-major:     row t holds the channels of sample t, padded to an even word count
//!   DM arena:     each buffer, one after the other; a ring has H + 32 rows
//! channel-major:  each channel holds its samples, one after the other
//!   DM arena:     planes of P words; channel c of a buffer is in plane (its first plane + c),
//!                 at the same offset in each plane, so every buffer steps P words a channel.
//!                 A ring has H + 32 rows rounded up to whole calls (a call never wraps), then
//!                 a guard word (a copy of row 0) and a pad word.
//! PM arena:       the weights of each convolution, in kernel order (see `kernels`)
//! state:          the base and cursor of each ring
//! ```
//!
//! A time-major convolution computes two output channels per instruction in SIMD: PEx output
//! `o`, PEy output `o + 1`. Both read the same input value (I1 broadcast) and adjacent
//! weights, so the weights of an output pair are interleaved. An odd last output channel gets
//! zero weights for its missing partner (rows have an even word count, so its column exists).
//!
//! A channel-major convolution computes two samples per instruction: PEx row `t`, PEy row
//! `t + 1` of the same output channel. One SIMD load reads an input channel at both rows, and
//! each weight is stored twice. No PE lane is idle for an odd channel count. A load at a ring's
//! last row gets the guard word as its partner. Each input channel of a convolution with
//! history needs its own circular index register, and each output channel its own sum
//! register, so the plan is channel-major only when every buffer has at most
//! [`CHANNEL_MAJOR_CHANNELS`] channels, and only when it needs no more DM words than
//! time-major (whole-call rings cost more than they save for short histories).
//!
//! Some operations fuse into the convolution before them ([`Kernel::Conv`]): a one-channel
//! `accumulate` 1×1 convolution into the same output (the NAM input mixin) becomes one more
//! term, and an `add` into the output is added before the store. Channel-major plans also fuse
//! a ReLU or leaky ReLU of the output, then an `add` or `copy` of the output into another
//! buffer (the NAM head sum). Time-major sums keep the host's order; channel-major sums take
//! the taps first, then the input channels.

use super::template::BLOCK_SAMPLES;
use crate::network::{Activation, Network, Op};

/// Rows of one call.
const ROWS: u32 = BLOCK_SAMPLES;

/// The most channels of a buffer in a channel-major plan: a convolution reads each input
/// channel with history through its own circular index register (I1, I2, I4 and I5) and sums
/// each output channel in its own register (F12-F15).
pub const CHANNEL_MAJOR_CHANNELS: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    TimeMajor,
    ChannelMajor,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameBuffer {
    pub channels: u32,
    /// Past rows a convolution reads (0: no ring).
    pub history: u32,
    /// Word offset in the DM arena of channel 0, row 0.
    pub offset: u32,
    /// Rows of the ring (history and this call), or of this call when there is no history.
    pub rows: u32,
    /// Words from one row to the next.
    pub row_words: u32,
    /// Words from one channel to the next.
    pub channel_words: u32,
}

impl FrameBuffer {
    /// Words that circular addressing wraps over: the whole ring (time-major) or the ring of
    /// one channel (channel-major).
    pub fn ring_words(&self) -> u32 {
        self.rows * self.row_words
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FramePlan {
    pub order: Order,
    pub buffers: Vec<FrameBuffer>,
    /// Words of the DM arena.
    pub dm_words: u32,
    /// The PM arena: weight pairs and bias pairs of every convolution kernel.
    pub weights: Vec<f32>,
    /// The kernels in program order; together they run every operation once.
    pub kernels: Vec<Kernel>,
    /// Word offset in `weights` of the tanh constants ([`TANH_CONSTANTS`], each twice).
    pub tanh_constants: Option<u32>,
    /// Buffers with a ring, in buffer order; each has a cursor word in the state.
    pub rings: Vec<usize>,
}

impl FramePlan {
    pub fn new(network: &Network) -> Self {
        let history = network.history();
        let live = live_ranges(network);
        let allowed = network
            .buffers
            .iter()
            .all(|&channels| channels <= CHANNEL_MAJOR_CHANNELS);
        let time_major = time_major(network, &history, &live);
        let (order, (buffers, dm_words)) = match allowed
            .then(|| channel_major(network, &history, &live))
            .filter(|channel_major| channel_major.1 <= time_major.1)
        {
            Some(channel_major) => (Order::ChannelMajor, channel_major),
            None => (Order::TimeMajor, time_major),
        };
        let mut weights = Vec::new();
        let kernels = kernels(network, order, &mut weights);
        let tanh_constants = kernels
            .iter()
            .any(|kernel| matches!(kernel, Kernel::Tanh { .. }))
            .then(|| {
                let at = weights.len() as u32;
                weights.extend(TANH_CONSTANTS.iter().flat_map(|&c| [c, c]));
                at
            });
        Self {
            order,
            rings: (0..history.len()).filter(|&b| history[b] > 0).collect(),
            buffers,
            dm_words,
            weights,
            kernels,
            tanh_constants,
        }
    }

    /// Bytes of the PM arena.
    pub fn pm_words(&self) -> u32 {
        self.weights.len() as u32
    }
}

/// Rings persist across calls; a buffer without history lives from its first to its last use
/// in one call, so buffers without history whose ranges do not overlap share storage: a slot
/// is free for a buffer of the same `size` whose first use follows the slot's last.
#[derive(Default)]
struct Slots(Vec<Slot>);

struct Slot {
    /// What a buffer must match to share the slot: (time-major words, 0) or (channel-major
    /// channels, words of each).
    size: (u32, u32),
    /// Time-major: (offset, 0); channel-major: (first plane, offset in the plane).
    place: (u32, u32),
    free_after: usize,
}

impl Slots {
    fn reuse(&mut self, size: (u32, u32), (first, last): (usize, usize)) -> Option<(u32, u32)> {
        let slot = self
            .0
            .iter_mut()
            .find(|slot| slot.size == size && slot.free_after < first)?;
        slot.free_after = last;
        Some(slot.place)
    }

    fn add(&mut self, size: (u32, u32), place: (u32, u32), last: usize) {
        self.0.push(Slot {
            size,
            place,
            free_after: last,
        });
    }
}

fn time_major(
    network: &Network,
    history: &[usize],
    live: &[(usize, usize)],
) -> (Vec<FrameBuffer>, u32) {
    let mut offset = 0;
    let mut slots = Slots::default();
    let buffers = network
        .buffers
        .iter()
        .zip(history)
        .enumerate()
        .map(|(index, (&channels, &history))| {
            let channels = channels as u32;
            let mut buffer = FrameBuffer {
                channels,
                history: history as u32,
                offset: 0,
                rows: history as u32 + ROWS,
                row_words: channels + channels % 2,
                channel_words: 1,
            };
            let words = buffer.ring_words();
            if live[index].0 == usize::MAX {
                return buffer;
            }
            let reused = (history == 0)
                .then(|| slots.reuse((words, 0), live[index]))
                .flatten();
            buffer.offset = reused.map_or(offset, |(at, _)| at);
            if reused.is_none() {
                if history == 0 {
                    slots.add((words, 0), (offset, 0), live[index].1);
                }
                offset += words;
            }
            buffer
        })
        .collect();
    (buffers, offset)
}

/// Packs each buffer's channels into consecutive planes at one offset: each buffer takes the
/// planes whose highest fill is lowest, so buffers with fewer channels than the widest one
/// fill the planes evenly.
fn channel_major(
    network: &Network,
    history: &[usize],
    live: &[(usize, usize)],
) -> (Vec<FrameBuffer>, u32) {
    let planes = (0..network.buffers.len())
        .filter(|&b| live[b].0 != usize::MAX)
        .map(|b| network.buffers[b])
        .max()
        .unwrap_or(1);
    let mut fill = vec![0u32; planes];
    let mut slots = Slots::default();
    // (first plane, offset in the plane) of each buffer.
    let places: Vec<(u32, u32)> = network
        .buffers
        .iter()
        .zip(history)
        .enumerate()
        .map(|(index, (&channels, &history))| {
            if live[index].0 == usize::MAX {
                return (0, 0);
            }
            let region = region(history as u32);
            let key = (channels as u32, region);
            if history == 0
                && let Some(place) = slots.reuse(key, live[index])
            {
                return place;
            }
            let (plane, offset) = (0..=planes - channels)
                .map(|p| (p, fill[p..p + channels].iter().copied().max().unwrap_or(0)))
                .min_by_key(|&(p, top)| (top, p))
                .expect("the widest buffer fits the planes");
            fill[plane..plane + channels].fill(offset + region);
            let place = (plane as u32, offset);
            if history == 0 {
                slots.add(key, place, live[index].1);
            }
            place
        })
        .collect();
    let plane = fill.iter().copied().max().unwrap_or(0);
    let buffers = network
        .buffers
        .iter()
        .zip(history)
        .zip(places)
        .map(|((&channels, &history), (first, offset))| FrameBuffer {
            channels: channels as u32,
            history: history as u32,
            offset: first * plane + offset,
            rows: ring_rows(history as u32),
            row_words: 1,
            channel_words: plane,
        })
        .collect();
    // Each row pair loads the next one's first input and condition, so the last reads two
    // words past a call: past the arena when the buffer ends the last plane.
    (buffers, plane * planes as u32 + 2)
}

/// Channel-major rows of a ring: history and this call, rounded up to whole calls.
fn ring_rows(history: u32) -> u32 {
    (history + ROWS).next_multiple_of(ROWS)
}

/// Channel-major words of one channel: its rows, then a ring's guard and pad words.
fn region(history: u32) -> u32 {
    if history == 0 {
        ROWS
    } else {
        ring_rows(history) + 2
    }
}

/// The first and last operation that touches each buffer (buffer 0, the input, from the start).
fn live_ranges(network: &Network) -> Vec<(usize, usize)> {
    let mut live = vec![(usize::MAX, 0); network.buffers.len()];
    live[0].0 = 0;
    let mut touch = |buffer: usize, at: usize| {
        live[buffer].0 = live[buffer].0.min(at);
        live[buffer].1 = live[buffer].1.max(at);
    };
    for (at, op) in network.ops.iter().enumerate() {
        match op {
            Op::Gain { buffer, .. } | Op::Activation { buffer, .. } => touch(*buffer, at),
            Op::Conv { input, output, .. }
            | Op::Add { input, output }
            | Op::Copy { input, output } => {
                touch(*input, at);
                touch(*output, at);
            }
        }
    }
    // The output is read after the last operation.
    live[network.output].1 = usize::MAX;
    live
}

/// The constants of the tanh kernel in the order it loads them: the clamp, then the Padé
/// numerator and denominator coefficients, the reciprocal seed and Newton's 2.
pub const TANH_CONSTANTS: [f32; 10] = [
    -crate::graph::TANH_LIMIT,
    crate::graph::TANH_LIMIT,
    28.0,
    378.0,
    3150.0,
    17325.0,
    62370.0,
    135_135.0,
    f32::from_bits(crate::graph::RECIP_MAGIC),
    2.0,
];

/// What the code generator runs.
#[derive(Debug, Clone, PartialEq)]
pub enum Kernel {
    Conv(ConvKernel),
    /// A tanh activation, with the `add` (head sum) or `copy` of its result that follows it:
    /// `(the other buffer, true for a copy)`.
    Tanh {
        op: usize,
        sum: Option<(usize, bool)>,
    },
    /// An operation that runs alone (elementwise).
    Op(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConvKernel {
    /// The convolution.
    pub op: usize,
    /// A fused one-channel `accumulate` 1×1 convolution into the same output: its input
    /// buffer. Its weights follow the convolution's in each output pair.
    pub condition: Option<usize>,
    /// Added to the sum before the store: the output itself (`accumulate`) or the input of a
    /// fused `add`.
    pub residual: Option<usize>,
    /// Channel-major: the negative slope of a fused ReLU (0) or leaky ReLU of the output.
    pub activation: Option<f32>,
    /// Channel-major: a fused `add` (false) or `copy` (true) of the output, after the
    /// activation, into another buffer.
    pub sum: Option<(usize, bool)>,
    /// Word offset in [`FramePlan::weights`]: time-major, of the weight pairs; channel-major,
    /// of the stream ([`Lanes`]).
    pub weights: u32,
    /// Time-major: word offset of the bias pairs.
    pub bias: u32,
}

impl ConvKernel {
    /// Multiply-adds of one output: the convolution's terms, plus one for the condition.
    pub fn terms(&self, network: &Network) -> usize {
        let Op::Conv { input, kernel, .. } = &network.ops[self.op] else {
            unreachable!("a convolution kernel runs a convolution")
        };
        network.buffers[*input] * kernel + usize::from(self.condition.is_some())
    }
}

/// A term of a channel-major convolution, in the order the kernel sums them: each tap, oldest
/// first, over the input channels; then the fused condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Term {
    Input { channel: usize, tap: usize },
    Condition,
}

pub fn terms(inputs: usize, taps: usize, condition: bool) -> Vec<Term> {
    (0..taps)
        .flat_map(|tap| (0..inputs).map(move |channel| Term::Input { channel, tap }))
        .chain(condition.then_some(Term::Condition))
        .collect()
}

/// The accumulator lanes of a channel-major convolution: one per output channel. A single
/// output takes two lanes that split its terms, so that each multiply-add adds a product from
/// two instructions before; the lanes are added at the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lanes {
    pub outputs: usize,
}

impl Lanes {
    pub fn count(self) -> usize {
        self.outputs.max(2)
    }

    /// The multiply-adds of one row pair, in order: `(term, lane)`.
    pub fn macs(self, terms: usize) -> Vec<(usize, usize)> {
        (0..terms)
            .flat_map(|term| {
                let lanes = if self.outputs == 1 {
                    term % 2..term % 2 + 1
                } else {
                    0..self.outputs
                };
                lanes.map(move |lane| (term, lane))
            })
            .collect()
    }

    /// Words of the weight stream: a bias pair per lane, then a weight pair per multiply-add.
    /// Each pair holds one value twice (PEx and PEy).
    pub fn stream_words(self, terms: usize) -> u32 {
        (2 * (self.count() + self.macs(terms).len())) as u32
    }
}

/// Groups the operations into kernels and packs their weights.
fn kernels(network: &Network, order: Order, packed: &mut Vec<f32>) -> Vec<Kernel> {
    let ops = &network.ops;
    let mut kernels = Vec::new();
    let mut at = 0;
    while at < ops.len() {
        if let Op::Activation {
            buffer,
            function: Activation::Tanh,
        } = &ops[at]
        {
            let sum = match ops.get(at + 1) {
                Some(Op::Add { input, output }) if input == buffer && output != buffer => {
                    Some((*output, false))
                }
                Some(Op::Copy { input, output }) if input == buffer && output != buffer => {
                    Some((*output, true))
                }
                _ => None,
            };
            kernels.push(Kernel::Tanh { op: at, sum });
            at += 1 + usize::from(sum.is_some());
            continue;
        }
        let Op::Conv {
            input,
            output,
            kernel,
            weights,
            bias,
            accumulate,
            ..
        } = &ops[at]
        else {
            kernels.push(Kernel::Op(at));
            at += 1;
            continue;
        };
        let mut next = at + 1;
        let condition = match ops.get(next) {
            Some(Op::Conv {
                input: c,
                output: o,
                kernel: 1,
                weights: w,
                bias: None,
                accumulate: true,
                ..
            // Not after an accumulating convolution: the host adds the old output before the
            // condition, the fused kernel after it.
            }) if o == output && c != output && network.buffers[*c] == 1 && !accumulate => {
                next += 1;
                Some((*c, w.as_slice()))
            }
            _ => None,
        };
        let residual = if *accumulate {
            Some(*output)
        } else {
            match ops.get(next) {
                Some(Op::Add {
                    input: r,
                    output: o,
                }) if o == output => {
                    next += 1;
                    Some(*r)
                }
                _ => None,
            }
        };
        let (mut activation, mut sum) = (None, None);
        if order == Order::ChannelMajor {
            if let Some(Op::Activation { buffer, function }) = ops.get(next)
                && buffer == output
            {
                activation = match function {
                    Activation::Relu => Some(0.0),
                    Activation::LeakyRelu { negative_slope } => Some(*negative_slope),
                    Activation::Tanh | Activation::Hardtanh => None,
                };
                next += usize::from(activation.is_some());
            }
            // An add reads the other buffer through the residual's index register.
            sum = match ops.get(next) {
                Some(Op::Add { input, output: o })
                    if input == output && o != output && residual.is_none() =>
                {
                    Some((*o, false))
                }
                Some(Op::Copy { input, output: o }) if input == output && o != output => {
                    Some((*o, true))
                }
                _ => None,
            };
            next += usize::from(sum.is_some());
        }
        let (inputs, outputs) = (network.buffers[*input], network.buffers[*output]);
        let weight_at = packed.len() as u32;
        let weight = |o: usize, i: usize, k: usize| weights[(o * inputs + i) * kernel + k];
        let bias_of = |o: usize| bias.as_ref().map_or(0.0, |b| b[o]);
        let bias_at = match order {
            Order::TimeMajor => {
                // Per output pair: the terms in the host's order (input, then tap), then the
                // condition.
                for o in (0..outputs).step_by(2) {
                    let pair = |value: &dyn Fn(usize) -> f32| {
                        [o, o + 1].map(|o| if o < outputs { value(o) } else { 0.0 })
                    };
                    for i in 0..inputs {
                        for k in 0..*kernel {
                            packed.extend(pair(&|o| weight(o, i, k)));
                        }
                    }
                    if let Some((_, w)) = condition {
                        packed.extend(pair(&|o| w[o]));
                    }
                }
                let bias_at = packed.len() as u32;
                for o in (0..outputs).step_by(2) {
                    packed.extend([o, o + 1].map(|o| if o < outputs { bias_of(o) } else { 0.0 }));
                }
                bias_at
            }
            Order::ChannelMajor => {
                let terms = terms(inputs, *kernel, condition.is_some());
                let lanes = Lanes { outputs };
                for lane in 0..lanes.count() {
                    let value = if lane < outputs { bias_of(lane) } else { 0.0 };
                    packed.extend([value; 2]);
                }
                for (term, lane) in lanes.macs(terms.len()) {
                    let o = lane % outputs;
                    let value = match terms[term] {
                        Term::Input { channel, tap } => weight(o, channel, tap),
                        Term::Condition => condition.expect("a condition term").1[o],
                    };
                    packed.extend([value; 2]);
                }
                0
            }
        };
        kernels.push(Kernel::Conv(ConvKernel {
            op: at,
            condition: condition.map(|(c, _)| c),
            residual,
            activation,
            sum,
            weights: weight_at,
            bias: bias_at,
        }));
        at = next;
    }
    kernels
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NetworkBuilder;

    /// Time-major (a convolution with history reads 5 channels): rings hold history plus one
    /// call; a dead buffer's storage is reused; weights are interleaved by output pair with the
    /// bias pairs after them, and an odd output gets a zero partner.
    #[test]
    fn time_major_plan_lays_out_rings_and_interleaved_weights() {
        let mut net = NetworkBuilder::new();
        let x = net.input();
        let a = net.buffer(5);
        let b = net.buffer(1);
        // a[o] = bias + w·x; b = conv(a) with kernel 2, dilation 5.
        net.conv(
            x,
            a,
            1,
            1,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            Some(vec![0.1, 0.2, 0.3, 0.4, 0.5]),
            false,
        );
        net.conv(
            a,
            b,
            2,
            5,
            (10..20).map(|n| n as f32).collect(),
            None,
            false,
        );
        let plan = FramePlan::new(&net.finish(b));

        assert_eq!(plan.order, Order::TimeMajor);
        assert_eq!(plan.rings, [1]);
        let [x, a, b] = &plan.buffers[..] else {
            panic!()
        };
        assert_eq!(
            (x.offset, x.ring_words()),
            (0, 64),
            "rows have an even word count"
        );
        assert_eq!((a.offset, a.history, a.ring_words()), (64, 5, 37 * 6));
        // The input is dead after the first convolution, so the output takes its storage.
        assert_eq!((b.offset, b.ring_words()), (0, 64));
        assert_eq!(plan.dm_words, 64 + 222);

        let [Kernel::Conv(first), Kernel::Conv(second)] = &plan.kernels[..] else {
            panic!("two convolution kernels: {:?}", plan.kernels)
        };
        assert_eq!(
            (first.weights, first.bias, second.weights, second.bias),
            (0, 6, 12, 32)
        );
        #[rustfmt::skip]
        assert_eq!(plan.weights, [
            // first conv: pairs (0, 1), (2, 3) and (4, -), then their biases
            1.0, 2.0, 3.0, 4.0, 5.0, 0.0,
            0.1, 0.2, 0.3, 0.4, 0.5, 0.0,
            // second conv: one output (0, -); input 0 taps 0 and 1, then inputs 1 to 4
            10.0, 0.0, 11.0, 0.0, 12.0, 0.0, 13.0, 0.0, 14.0, 0.0,
            15.0, 0.0, 16.0, 0.0, 17.0, 0.0, 18.0, 0.0, 19.0, 0.0,
            0.0, 0.0,
        ][..]);
    }

    /// Channel-major (it needs fewer DM words than time-major's padded rows): each buffer's
    /// channels take consecutive planes at one offset; a ring has whole calls of rows and a
    /// guard; each output group's stream has a bias pair per lane, then a weight pair per
    /// multiply-add, taps first; a single output takes two lanes.
    #[test]
    fn channel_major_plan_packs_planes_and_paired_weights() {
        let mut net = NetworkBuilder::new();
        let x = net.input();
        let a = net.buffer(3);
        let b = net.buffer(1);
        net.conv(
            x,
            a,
            1,
            1,
            vec![1.0, 2.0, 3.0],
            Some(vec![0.1, 0.2, 0.3]),
            false,
        );
        net.conv(
            a,
            b,
            2,
            100,
            vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            None,
            false,
        );
        let plan = FramePlan::new(&net.finish(b));

        assert_eq!(plan.order, Order::ChannelMajor);
        let [x, a, b] = &plan.buffers[..] else {
            panic!()
        };
        // Plane 0 holds x (32 words); a takes planes 0-2 above it: 160 rows, guard and pad.
        assert_eq!((x.offset, x.rows), (0, 32));
        assert_eq!((a.offset, a.rows, a.channel_words), (32, 160, 194));
        // b reuses x's storage. Time-major would take 64 + 132 · 4 words.
        assert_eq!(b.offset, 0);
        assert_eq!(plan.dm_words, 3 * 194 + 2);

        let [Kernel::Conv(first), Kernel::Conv(second)] = &plan.kernels[..] else {
            panic!("two convolution kernels: {:?}", plan.kernels)
        };
        assert_eq!((first.weights, second.weights), (0, 12));
        #[rustfmt::skip]
        assert_eq!(plan.weights, [
            // first conv: one group of three lanes, then one term
            0.1, 0.1, 0.2, 0.2, 0.3, 0.3,
            1.0, 1.0, 2.0, 2.0, 3.0, 3.0,
            // second conv: two lanes without bias; taps (oldest first) over the inputs
            0.0, 0.0, 0.0, 0.0,
            4.0, 4.0, 6.0, 6.0, 8.0, 8.0, 5.0, 5.0, 7.0, 7.0, 9.0, 9.0,
        ][..]);
    }

    /// Channel-major plans fuse a leaky ReLU and the head sum into the convolution before them.
    #[test]
    fn channel_major_convolutions_fuse_activation_and_sum() {
        let mut net = NetworkBuilder::new();
        let x = net.input();
        let (z, sum) = (net.buffer(3), net.buffer(3));
        net.conv(x, z, 1, 1, vec![1.0, -1.0, 0.5], None, false);
        net.activation(
            z,
            Activation::LeakyRelu {
                negative_slope: 0.25,
            },
        );
        net.copy(z, sum);
        net.conv(x, z, 1, 1, vec![0.5, 2.0, -1.0], None, false);
        net.add(z, sum);
        let y = net.buffer(1);
        net.conv(sum, y, 1, 1, vec![1.0, 1.0, 1.0], None, false);
        let plan = FramePlan::new(&net.finish(y));
        assert_eq!(plan.order, Order::ChannelMajor);
        let fused: Vec<_> = plan
            .kernels
            .iter()
            .map(|kernel| match kernel {
                Kernel::Conv(conv) => (conv.activation, conv.sum),
                other => panic!("only convolutions: {other:?}"),
            })
            .collect();
        assert_eq!(
            fused,
            [
                (Some(0.25), Some((2, true))),
                (None, Some((2, false))),
                (None, None)
            ]
        );
    }

    /// A buffer that no operation touches takes no storage and does not shorten the life of a
    /// slot: here `x` (live to the add) and `y` must not share storage.
    #[test]
    fn unused_buffers_do_not_free_live_storage() {
        let mut net = NetworkBuilder::new();
        let x = net.input();
        let _unused = net.buffer(1);
        let (a, y) = (net.buffer(1), net.buffer(1));
        net.copy(x, a);
        net.conv(a, y, 1, 1, vec![2.0], None, false);
        net.activation(y, crate::Activation::Relu);
        net.add(x, y);
        let plan = FramePlan::new(&net.finish(y));
        assert_ne!(plan.buffers[0].offset, plan.buffers[3].offset);
    }

    /// A one-channel accumulate after an accumulating convolution is not fused: the host adds
    /// the old output first, the fused kernel would add it last.
    #[test]
    fn a_condition_after_an_accumulating_convolution_runs_alone() {
        let mut net = NetworkBuilder::new();
        let x = net.input();
        let y = net.buffer(1);
        net.conv(x, y, 1, 1, vec![0.0], Some(vec![16_777_216.0]), false);
        net.conv(x, y, 1, 1, vec![0.0], Some(vec![-16_777_216.0]), true);
        net.conv(x, y, 1, 1, vec![1.0], None, true);
        let plan = FramePlan::new(&net.finish(y));
        let conditions: Vec<_> = plan
            .kernels
            .iter()
            .map(|kernel| match kernel {
                Kernel::Conv(conv) => conv.condition,
                _ => panic!("only convolutions"),
            })
            .collect();
        // The second has a bias and the third follows an accumulating one: three kernels.
        assert_eq!(conditions, [None, None, None], "{:?}", plan.kernels);
    }
}
