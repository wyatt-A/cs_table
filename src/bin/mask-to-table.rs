use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use array_lib::io_cfl::read_cfl;
use clap::Parser;
use itertools::Itertools;
use num_complex::Complex32;
use num_traits::Zero;

#[derive(Parser,Debug)]
struct Args {
    mask_cfl:PathBuf,
    output_txt:PathBuf,

    /// sort table by increasing coordinate radius
    #[arg(short,long,default_value_t = false)]
    sort:bool,

    /// split table into chunks of n coordinates
    #[arg(long)]
    split:Option<usize>
}

fn main() {

    let args = Args::parse();

    let (msk,dims) = read_cfl(&args.mask_cfl);

    let [ny,nz,..] = *dims.shape();
    assert_eq!(ny * nz, msk.len(),"expected a 2-D mask");

    let mut tmp = dims.alloc(Complex32::ZERO);
    dims.fftshift(&msk,&mut tmp,false);

    let mut coords = vec![];

    tmp.into_iter().enumerate().for_each(|(i,b)|{
        if !b.is_zero() {
            let [y, z, ..] = dims.calc_idx_centered(i);
            coords.push([y,z]);
        }
    });

    if args.sort {
        coords.sort_by(|a,b|{
            let c1 = a[0] * a[0] + a[1] * a[1];
            let c2 = b[0] * b[0] + b[1] * b[1];
            c1.cmp(&c2)
        })
    }

    let s:Vec<_> = coords.into_iter().map(|c|{
        [c[0].to_string(),c[1].to_string()]
    }).collect();

    if let Some(n) = args.split {
        let base_name = args.output_txt.file_name().unwrap().to_str().unwrap();
        s.chunks(n).enumerate().for_each(|(i,chunk)|{
            let f_name = args.output_txt.with_file_name(format!("{}_{}",base_name,i));
            let mut f = File::create(f_name).unwrap();
            let s = chunk.iter().flatten().join("\n");
            f.write_all(s.as_bytes()).unwrap();
        })
    }else {
        let mut f = File::create(args.output_txt).unwrap();
        let s = s.iter().flatten().join("\n");
        f.write_all(s.as_bytes()).unwrap();
    }

}