use std::path::PathBuf;
use array_lib::ArrayDim;
use array_lib::io_cfl::write_cfl;
use clap::Parser;
use num_complex::Complex32;
use rand::random;
use cs_table::vd::{gen_pdf, gen_vd_mask};
use rayon::prelude::*;

#[derive(Parser,Debug)]
struct Args {
    /// output mask as cfl array
    output_cfl: PathBuf,

    /// grid size along y-axis
    #[arg(long, default_value_t = 256)]
    ny: usize,

    /// grid size along z-axis
    #[arg(long, default_value_t = 256)]
    nz: usize,

    /// shape parameter a
    #[arg(long, default_value_t = 1.8)]
    pa: f64,

    /// shape parameter b
    #[arg(long, default_value_t = 5.4)]
    pb: f64,

    /// acceleration factor
    #[arg(long, default_value_t = 8.0)]
    accel: f64,

    /// number of independently sampled masks to generate
    #[arg(long, short, default_value_t = 1)]
    n_masks: usize,

    #[arg(long, short='s')]
    rng_seed:Option<u64>,
}

fn main() {
    let args = Args::parse();
    println!("{:#?}",args);
    
    let mask_dims = ArrayDim::from_shape(&[args.ny,args.nz,args.n_masks]);
    let mut mask_buff = mask_dims.alloc(Complex32::ZERO);
    let pdf = gen_pdf(args.ny, args.nz, args.pa, args.pb, 1./args.accel);
    mask_buff.par_chunks_exact_mut(args.ny*args.nz).for_each(|mask|{
        let seed:u64 = if let Some(seed) = args.rng_seed {
            seed
        }else {
            random()
        };
        let m:Vec<_> = gen_vd_mask(&pdf,seed).into_iter().map(|x| if x {Complex32::ONE} else {Complex32::ZERO}).collect();
        mask.copy_from_slice(&m);
    });
    write_cfl(args.output_cfl,&mask_buff,mask_dims);
}